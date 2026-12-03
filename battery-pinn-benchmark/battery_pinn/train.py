"""Training: Adam on freshly sampled points, then optionally L-BFGS on a fixed set."""
import copy
import time
from dataclasses import dataclass, field, replace

import torch
from torch.nn.utils import parameters_to_vector

from .model import MLP, Formulation, loss_terms
from .problem import ParticleProblem

DEFAULT_WEIGHTS = {"pde": 100.0, "initial": 10.0, "centre": 1.0, "surface": 10.0}


@dataclass(frozen=True)
class TrainConfig:
    name: str
    formulation: Formulation
    adam_steps: int = 8000
    lbfgs_steps: int = 0
    learning_rate: float = 1e-3
    n_interior: int = 3000
    n_boundary: int = 500
    hidden_layers: int = 5
    width: int = 32
    weights: dict = field(default_factory=lambda: dict(DEFAULT_WEIGHTS))
    validate_every: int = 100
    seed: int = 0


# The ablation: the two corrections alone and together (a 2 x 2 design, Adam only),
# then L-BFGS refinement of the combination (E) and of the original (F), so that the
# effect of the corrections can be told apart from the effect of the optimizer.
# Everything else is held fixed.
CONFIGS = {
    "A": TrainConfig("A: as first written", Formulation("penalty", "divided")),
    "B": TrainConfig("B: exact initial condition only", Formulation("exact", "divided")),
    "C": TrainConfig("C: multiplied residual only", Formulation("penalty", "multiplied")),
    "D": TrainConfig("D: both corrections", Formulation("exact", "multiplied")),
    "E": TrainConfig("E: D, then L-BFGS", Formulation("exact", "multiplied"), lbfgs_steps=1000),
    "F": TrainConfig("F: A, then L-BFGS", Formulation("penalty", "divided"), lbfgs_steps=1000),
}


@dataclass
class TrainResult:
    net: torch.nn.Module
    config: TrainConfig
    history: list            # one dict per validation check
    best_step: int
    best_validation_loss: float
    seconds: float
    lbfgs_iterations: int = 0  # L-BFGS iterations actually taken (it can stop before config.lbfgs_steps)


def weighted_total(terms: dict, weights: dict) -> torch.Tensor:
    return sum(weights[k] * v for k, v in terms.items())


def _validation_loss(net, problem, config) -> float:
    # The same points every time, so successive checks are comparable.
    g = torch.Generator().manual_seed(10_000 + config.seed)
    terms = loss_terms(net, problem, config.formulation, config.n_interior, config.n_boundary, generator=g)
    return float(weighted_total(terms, config.weights).detach())


def train(problem: ParticleProblem, config: TrainConfig, log=None) -> TrainResult:
    """Train one network. The returned network is the one with the lowest validation loss.

    Adam runs in single precision. L-BFGS, where used, runs in double precision: in single
    precision its line search stopped finding a lower loss after about 200 iterations for
    configuration F, and every later call returned without moving the weights. The history
    records the L-BFGS iterations actually taken, not the number asked for.
    """
    torch.manual_seed(config.seed)
    sampler = torch.Generator().manual_seed(config.seed)
    net = MLP(config.hidden_layers, config.width)
    opt = torch.optim.Adam(net.parameters(), lr=config.learning_rate)
    history = []
    best_loss, best_state, best_step = float("inf"), None, 0
    start = time.perf_counter()

    def check(step, stage, **extra):
        nonlocal best_loss, best_state, best_step
        v = _validation_loss(net, problem, config)
        history.append({"step": step, "stage": stage, "validation_loss": v,
                        "seconds": time.perf_counter() - start, **extra})
        if v < best_loss:
            best_loss, best_state, best_step = v, copy.deepcopy(net.state_dict()), step
        if log:
            log(f"  {config.name} | step {step:5d} ({stage}) | validation loss {v:.3e}")

    for step in range(config.adam_steps):
        opt.zero_grad()
        terms = loss_terms(net, problem, config.formulation, config.n_interior, config.n_boundary, generator=sampler)
        weighted_total(terms, config.weights).backward()
        opt.step()
        if (step + 1) % config.validate_every == 0 or step + 1 == config.adam_steps:
            check(step + 1, "adam")
    if best_state is None:                    # no Adam steps: start from the initial network
        check(0, "initial")

    lbfgs_iterations = 0
    if config.lbfgs_steps:
        net.load_state_dict(best_state)       # refine the best Adam network, not the last one
        net.double()
        fixed = torch.Generator().manual_seed(20_000 + config.seed).get_state()
        lbfgs = torch.optim.LBFGS(net.parameters(), lr=1.0, max_iter=config.validate_every, history_size=50,
                                  line_search_fn="strong_wolfe", tolerance_grad=1e-10, tolerance_change=1e-14)
        group = lbfgs.param_groups[0]

        def closure():
            lbfgs.zero_grad()
            g = torch.Generator()
            g.set_state(fixed)                 # the same training points at every evaluation
            loss = weighted_total(loss_terms(net, problem, config.formulation, config.n_interior,
                                             config.n_boundary, generator=g), config.weights)
            loss.backward()
            return loss

        # One call to step() can end before max_iter (when it runs out of function
        # evaluations, or meets a tolerance), so count the iterations L-BFGS reports.
        while lbfgs_iterations < config.lbfgs_steps:
            group["max_iter"] = min(config.validate_every, config.lbfgs_steps - lbfgs_iterations)
            group["max_eval"] = group["max_iter"] * 5 // 4
            before = parameters_to_vector(net.parameters()).detach().clone()
            lbfgs.step(closure)
            done = lbfgs.state[group["params"][0]].get("n_iter", 0)
            if done == lbfgs_iterations:      # converged: no iteration was taken
                break
            lbfgs_iterations = done
            check(config.adam_steps + lbfgs_iterations, "lbfgs", lbfgs_iterations=lbfgs_iterations)
            if torch.equal(before, parameters_to_vector(net.parameters())):
                break                          # stalled: the line search found no lower loss
        if log and lbfgs_iterations < config.lbfgs_steps:
            log(f"  {config.name} | L-BFGS stopped after {lbfgs_iterations} of {config.lbfgs_steps} iterations")

    net.load_state_dict(best_state)
    return TrainResult(net=net, config=config, history=history, best_step=best_step,
                       best_validation_loss=best_loss, seconds=time.perf_counter() - start,
                       lbfgs_iterations=lbfgs_iterations)


def quick(config: TrainConfig) -> TrainConfig:
    """A cut-down configuration for smoke tests and CI."""
    return replace(config, adam_steps=200, lbfgs_steps=min(config.lbfgs_steps, 40),
                   n_interior=500, n_boundary=100, validate_every=20)
