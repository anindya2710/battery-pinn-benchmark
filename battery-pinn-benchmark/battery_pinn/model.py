"""The network, and the physics it is trained on."""
from dataclasses import dataclass

import torch

from .problem import ParticleProblem


@dataclass(frozen=True)
class Formulation:
    """How the physics enters the network.

    initial_condition
        "penalty": the network outputs c directly and a loss term pushes c(0, r)
        towards c0 (the first version of this code).
        "exact":   c = c0 + tau * N(tau, r), which equals c0 at tau = 0 whatever N is.
    residual
        "divided":    dc/dtau - T (c_rr + (2/r) c_r), sampled on [eps, 1] to avoid r = 0.
        "multiplied": r dc/dtau - T (r c_rr + 2 c_r), the same equation times r, which
                      has no singular term and can be sampled on [0, 1].
    """
    initial_condition: str = "exact"
    residual: str = "multiplied"

    def __post_init__(self):
        if self.initial_condition not in ("penalty", "exact"):
            raise ValueError(f"unknown initial_condition {self.initial_condition!r}")
        if self.residual not in ("divided", "multiplied"):
            raise ValueError(f"unknown residual {self.residual!r}")


class MLP(torch.nn.Module):
    """Fully connected network (tau, r) -> one output, with tanh activations.

    hidden_layers counts the hidden layers of `width` units each; the default, five layers
    of 32, has 4,353 parameters.

    tanh rather than ReLU: the residual needs second derivatives in r, and the
    second derivative of a ReLU network is zero almost everywhere.
    """

    def __init__(self, hidden_layers: int = 5, width: int = 32):
        super().__init__()
        if hidden_layers < 1:
            raise ValueError("the network needs at least one hidden layer")
        layers = [torch.nn.Linear(2, width), torch.nn.Tanh()]
        for _ in range(hidden_layers - 1):
            layers += [torch.nn.Linear(width, width), torch.nn.Tanh()]
        layers.append(torch.nn.Linear(width, 1))
        self.layers = torch.nn.Sequential(*layers)

    def forward(self, tau: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
        return self.layers(torch.cat([tau, r], dim=1))


def grad(y: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """dy/dx for a column of outputs, keeping the graph for higher derivatives."""
    return torch.autograd.grad(y, x, torch.ones_like(y), create_graph=True)[0]


def concentration(net, tau, r, problem: ParticleProblem, form: Formulation) -> torch.Tensor:
    """c/c_max predicted at (tau, r)."""
    raw = net(tau, r)
    if form.initial_condition == "exact":
        return problem.c0 + tau * raw
    return raw


def pde_residual(net, tau, r, problem: ParticleProblem, form: Formulation) -> torch.Tensor:
    """Residual of the diffusion equation; zero where the network satisfies it."""
    c = concentration(net, tau, r, problem, form)
    c_tau, c_r = grad(c, tau), grad(c, r)
    c_rr = grad(c_r, r)
    t = problem.t_max
    if form.residual == "divided":
        return c_tau - t * (c_rr + 2.0 * c_r / (r + 1e-8))
    return r * c_tau - t * (r * c_rr + 2.0 * c_r)


def dtype_of(net) -> torch.dtype:
    """The floating-point type of a network's weights (float32, or float64 after L-BFGS)."""
    return next(net.parameters()).dtype


def loss_terms(net, problem: ParticleProblem, form: Formulation, n_interior: int, n_boundary: int,
               generator: torch.Generator | None = None) -> dict:
    """Mean squared error of each condition on freshly sampled points.

    Points are always drawn in single precision and then converted to the network's
    precision, so a given generator yields the same points for a float32 and a float64
    network, and validation losses before and after L-BFGS are measured on the same points.
    """
    dtype = dtype_of(net)
    rand = lambda n: torch.rand(n, 1, generator=generator).to(dtype)
    eps = 1e-3 if form.residual == "divided" else 0.0
    tau = rand(n_interior).requires_grad_()
    r = (eps + (1.0 - eps) * rand(n_interior)).requires_grad_()
    terms = {"pde": pde_residual(net, tau, r, problem, form).pow(2).mean()}

    tau_b = rand(n_boundary)
    r_centre = torch.zeros(n_boundary, 1, dtype=dtype, requires_grad=True)
    r_surface = torch.ones(n_boundary, 1, dtype=dtype, requires_grad=True)
    dc_centre = grad(concentration(net, tau_b, r_centre, problem, form), r_centre)
    dc_surface = grad(concentration(net, tau_b, r_surface, problem, form), r_surface)
    terms["centre"] = dc_centre.pow(2).mean()
    terms["surface"] = (dc_surface + problem.beta).pow(2).mean()

    if form.initial_condition == "penalty":
        c_start = concentration(net, torch.zeros(n_boundary, 1, dtype=dtype), rand(n_boundary), problem, form)
        terms["initial"] = (c_start - problem.c0).pow(2).mean()
    return terms


def predict(net, problem: ParticleProblem, form: Formulation, tau, r):
    """c/c_max on the grid tau x r, as a numpy array of shape (len(tau), len(r))."""
    import numpy as np

    tt, rr = np.meshgrid(np.asarray(tau, dtype=float), np.asarray(r, dtype=float), indexing="ij")
    dtype = dtype_of(net)
    with torch.no_grad():
        c = concentration(net, torch.tensor(tt.reshape(-1, 1), dtype=dtype),
                          torch.tensor(rr.reshape(-1, 1), dtype=dtype), problem, form)
    return c.numpy().reshape(tt.shape).astype(float)
