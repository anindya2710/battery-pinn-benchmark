from dataclasses import replace

import pytest
import torch

import battery_pinn.train as training
from battery_pinn.train import CONFIGS, _validation_loss, quick, train


def test_training_lowers_the_loss_and_returns_the_best_network(problem):
    cfg = replace(quick(CONFIGS["D"]), adam_steps=120, validate_every=20)
    result = train(problem, cfg)
    losses = [h["validation_loss"] for h in result.history]
    assert losses[-1] < losses[0]
    assert result.best_validation_loss == min(losses)
    assert result.best_step == result.history[losses.index(min(losses))]["step"]
    # the weights returned are the ones that scored that loss
    assert _validation_loss(result.net, problem, cfg) == result.best_validation_loss


def test_returned_network_is_the_best_one_not_the_last(problem, monkeypatch):
    # Make every later check look worse, so the best network is the one at the first check.
    real, calls = training._validation_loss, []

    def worse_each_time(net, problem, config):
        calls.append(None)
        return real(net, problem, config) + 10.0 * len(calls)

    monkeypatch.setattr(training, "_validation_loss", worse_each_time)
    cfg = replace(quick(CONFIGS["D"]), adam_steps=60, validate_every=20)
    result = train(problem, cfg)
    assert result.best_step == 20 and len(result.history) == 3
    monkeypatch.setattr(training, "_validation_loss", real)
    at_first_check = train(problem, replace(cfg, adam_steps=20))     # the same seed, stopped at step 20
    for a, b in zip(result.net.parameters(), at_first_check.net.parameters()):
        assert torch.equal(a, b)


def test_lbfgs_without_adam_starts_from_the_initial_network(problem):
    cfg = replace(quick(CONFIGS["E"]), adam_steps=0, lbfgs_steps=20, validate_every=20)
    result = train(problem, cfg)
    assert result.history[0]["stage"] == "initial" and result.history[0]["step"] == 0
    assert result.lbfgs_iterations > 0
    untrained = train(problem, replace(cfg, lbfgs_steps=0))
    assert [h["stage"] for h in untrained.history] == ["initial"] and untrained.best_step == 0


def test_same_seed_same_network(problem):
    cfg = replace(quick(CONFIGS["B"]), adam_steps=40, validate_every=20)
    a, b = train(problem, cfg), train(problem, cfg)
    for pa, pb in zip(a.net.parameters(), b.net.parameters()):
        assert torch.equal(pa, pb)


def test_lbfgs_stage_counts_the_iterations_it_actually_takes(problem):
    cfg = replace(quick(CONFIGS["E"]), adam_steps=40, lbfgs_steps=40, validate_every=20)
    result = train(problem, cfg)
    lbfgs = [h for h in result.history if h["stage"] == "lbfgs"]
    assert len(lbfgs) >= 2
    # each check is labelled with the cumulative iterations L-BFGS reported, not a nominal count
    assert [h["step"] for h in lbfgs] == [cfg.adam_steps + h["lbfgs_iterations"] for h in lbfgs]
    assert all(b["lbfgs_iterations"] > a["lbfgs_iterations"] for a, b in zip(lbfgs, lbfgs[1:]))
    # L-BFGS may stop early on another PyTorch version; what matters is that the count is the real one
    assert result.lbfgs_iterations == lbfgs[-1]["lbfgs_iterations"]
    assert 0 < result.lbfgs_iterations <= cfg.lbfgs_steps
    assert _validation_loss(result.net, problem, cfg) == pytest.approx(result.best_validation_loss, rel=1e-5)


def test_lbfgs_runs_in_double_precision_and_adam_in_single(problem):
    adam_only = train(problem, replace(quick(CONFIGS["D"]), adam_steps=20, validate_every=20))
    refined = train(problem, replace(quick(CONFIGS["E"]), adam_steps=20, lbfgs_steps=20, validate_every=20))
    assert next(adam_only.net.parameters()).dtype == torch.float32
    assert next(refined.net.parameters()).dtype == torch.float64
    assert adam_only.lbfgs_iterations == 0


def test_the_ablation_is_a_two_by_two_design_plus_refinement():
    forms = {k: (c.formulation.initial_condition, c.formulation.residual) for k, c in CONFIGS.items()}
    assert forms == {"A": ("penalty", "divided"), "B": ("exact", "divided"), "C": ("penalty", "multiplied"),
                     "D": ("exact", "multiplied"), "E": ("exact", "multiplied"), "F": ("penalty", "divided")}
    assert all(CONFIGS[k].lbfgs_steps == 0 for k in "ABCD")
    assert CONFIGS["E"].lbfgs_steps == CONFIGS["F"].lbfgs_steps > 0
    a = CONFIGS["A"]
    for c in CONFIGS.values():
        assert (c.adam_steps, c.hidden_layers, c.width, c.n_interior, c.weights) == (a.adam_steps, a.hidden_layers, a.width, a.n_interior, a.weights)
