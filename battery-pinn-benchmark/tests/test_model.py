import numpy as np
import pytest
import torch

from battery_pinn.model import MLP, Formulation, concentration, loss_terms, pde_residual, predict


class Exact(torch.nn.Module):
    """Stands in for a network: c = r^2 + 6 T tau solves dc/dtau = T (c_rr + 2 c_r / r)."""

    def __init__(self, t_max):
        super().__init__()
        self.t_max = t_max

    def forward(self, tau, r):
        return r ** 2 + 6.0 * self.t_max * tau


@pytest.mark.parametrize("residual", ["divided", "multiplied"])
def test_residual_is_zero_on_an_exact_solution(problem, residual):
    form = Formulation("penalty", residual)
    tau = torch.rand(200, 1, dtype=torch.float64).requires_grad_()
    r = (0.05 + 0.95 * torch.rand(200, 1, dtype=torch.float64)).requires_grad_()
    res = pde_residual(Exact(problem.t_max), tau, r, problem, form)
    # the divided form adds 1e-8 to r, which leaves a residual of order 1e-7
    assert res.abs().max().item() < (1e-6 if residual == "divided" else 1e-9)


def test_residual_is_nonzero_when_the_equation_is_broken(problem):
    class Wrong(Exact):
        def forward(self, tau, r):
            return r ** 2 + 5.0 * self.t_max * tau
    tau = torch.rand(50, 1).requires_grad_()
    r = (0.1 + 0.9 * torch.rand(50, 1)).requires_grad_()
    assert pde_residual(Wrong(problem.t_max), tau, r, problem, Formulation("penalty", "multiplied")).abs().min() > 0.1


def test_exact_initial_condition_holds_for_any_weights(problem):
    torch.manual_seed(3)
    net = MLP()
    c = concentration(net, torch.zeros(100, 1), torch.rand(100, 1), problem, Formulation("exact"))
    assert torch.allclose(c, torch.full_like(c, problem.c0))


def test_multiplied_residual_is_finite_at_the_centre_and_divided_is_not_usable(problem):
    torch.manual_seed(0)
    net = MLP()
    tau = torch.rand(20, 1).requires_grad_()
    r = torch.zeros(20, 1, requires_grad=True)
    multiplied = pde_residual(net, tau, r, problem, Formulation("exact", "multiplied"))
    divided = pde_residual(net, tau, r, problem, Formulation("exact", "divided"))
    assert torch.isfinite(multiplied).all() and multiplied.abs().max() < 10
    assert divided.abs().max() > 1e4      # 2/r blows up the residual at the centre


def test_loss_terms_present(problem):
    net = MLP(hidden_layers=2, width=8)
    assert set(loss_terms(net, problem, Formulation("penalty", "divided"), 10, 5)) == {"pde", "centre", "surface", "initial"}
    assert set(loss_terms(net, problem, Formulation("exact", "multiplied"), 10, 5)) == {"pde", "centre", "surface"}


def test_default_network_is_five_hidden_layers_of_32():
    net = MLP()
    hidden = [m for m in net.layers if isinstance(m, torch.nn.Linear)][:-1]
    assert len(hidden) == 5 and all(m.out_features == 32 for m in hidden)
    assert sum(p.numel() for p in net.parameters()) == 4353      # as stated in the README
    with pytest.raises(ValueError):
        MLP(hidden_layers=0)


def test_unknown_options_are_rejected():
    with pytest.raises(ValueError):
        Formulation("soft", "multiplied")
    with pytest.raises(ValueError):
        Formulation("exact", "times_r")


def test_predict_shape(problem):
    c = predict(MLP(hidden_layers=2, width=8), problem, Formulation(), np.linspace(0, 1, 7), np.linspace(0, 1, 5))
    assert c.shape == (7, 5)


def test_same_points_and_loss_in_single_and_double_precision(problem):
    # Validation before L-BFGS (float32) and during it (float64) must use the same points.
    torch.manual_seed(1)
    net32 = MLP(hidden_layers=2, width=8)
    net64 = MLP(hidden_layers=2, width=8)
    net64.load_state_dict(net32.state_dict())
    net64.double()
    form = Formulation("penalty", "divided")
    l32 = loss_terms(net32, problem, form, 200, 50, generator=torch.Generator().manual_seed(7))
    l64 = loss_terms(net64, problem, form, 200, 50, generator=torch.Generator().manual_seed(7))
    for k in l32:
        assert l64[k].dtype == torch.float64
        assert l64[k].item() == pytest.approx(l32[k].item(), rel=1e-4)
    c32 = predict(net32, problem, form, np.linspace(0, 1, 5), np.linspace(0, 1, 4))
    c64 = predict(net64, problem, form, np.linspace(0, 1, 5), np.linspace(0, 1, 4))
    assert np.allclose(c32, c64, atol=1e-6)
