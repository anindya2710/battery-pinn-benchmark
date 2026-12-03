import numpy as np
import pytest

from battery_pinn import analytic
from battery_pinn.metrics import cell_average, compare, volume_average


def test_volume_average_of_a_constant():
    r = np.linspace(0, 1, 501)
    assert volume_average(np.full((1, 501), 0.7), r)[0] == pytest.approx(0.7, rel=1e-5)


def test_exact_solution_scores_zero_error_and_closes_the_mass_balance(problem):
    tau, r = np.linspace(0, 1, 41), np.linspace(0, 1, 801)
    exact = analytic.concentration(problem, tau, r)
    m = compare(exact, exact, tau, r, problem)
    assert m["relative_l2"] == 0.0 and m["max_abs"] == 0.0
    assert m["mass_balance_max_abs"] < 1e-5


def test_an_offset_shows_up_in_every_measure(problem):
    tau, r = np.linspace(0, 1, 11), np.linspace(0, 1, 101)
    exact = analytic.concentration(problem, tau, r)
    m = compare(exact + 0.01, exact, tau, r, problem, ocp=lambda c: 0.1 * c)
    assert m["max_abs"] == pytest.approx(0.01)
    assert m["surface_end_abs"] == pytest.approx(0.01)
    assert m["mass_balance_max_abs"] == pytest.approx(0.01, rel=1e-3)
    assert m["surface_ocp_max_mV"] == pytest.approx(1.0)


def test_cell_average_weights_cells_by_volume():
    edges = np.linspace(0, 1, 21)
    assert cell_average(np.full((1, 20), 0.7), edges)[0] == pytest.approx(0.7)
    # a cell value of 1 in the outer cell only: its share of the volume is 1 - 0.95^3
    c = np.zeros((1, 20))
    c[0, -1] = 1.0
    assert cell_average(c, edges)[0] == pytest.approx(1 - 0.95 ** 3)
    with pytest.raises(ValueError):
        cell_average(np.ones((1, 19)), edges[1:])


def test_cell_centres_need_cell_volumes_and_the_true_surface(problem):
    # Simpson's rule over cell centres leaves out the volume beyond the outer centres,
    # so even the exact solution would appear to break the mass balance.
    edges = np.linspace(0, 1, 21)
    centres = 0.5 * (edges[1:] + edges[:-1])
    tau = np.linspace(0, 1, 11)
    exact = analytic.concentration(problem, tau, centres)
    naive = compare(exact, exact, tau, centres, problem)
    assert naive["mass_balance_max_abs"] > 0.05
    # The cell averages of the exact solution conserve mass to quadrature accuracy.
    fine = np.linspace(0, 1, 20001)           # cell i spans fine[1000 i : 1000 (i + 1) + 1]
    profile = analytic.concentration(problem, tau, fine)
    cells = np.stack([[3 * np.trapezoid(row[s] * fine[s] ** 2, fine[s]) / (fine[s][-1] ** 3 - fine[s][0] ** 3)
                       for s in (slice(1000 * i, 1000 * (i + 1) + 1) for i in range(20))] for row in profile])
    surface = analytic.concentration(problem, tau, [1.0])[:, 0]
    m = compare(cells, cells, tau, centres, problem, edges=edges, surface=(surface + 0.002, surface))
    assert m["mass_balance_max_abs"] < 1e-6
    assert m["surface_max_abs"] == pytest.approx(0.002) and m["surface_end_abs"] == pytest.approx(0.002)


def test_early_and_late_errors_are_split_at_a_tenth_of_the_run(problem):
    tau, r = np.linspace(0, 1, 11), np.linspace(0, 1, 21)
    exact = analytic.concentration(problem, tau, r)
    pred = exact.copy()
    pred[1, 5] += 0.02          # tau = 0.1: counts as late
    pred[0, 5] += 0.03          # tau = 0: counts as early
    m = compare(pred, exact, tau, r, problem)
    assert m["max_abs_early"] == pytest.approx(0.03) and m["max_abs_late"] == pytest.approx(0.02)


def test_a_run_entirely_after_the_split_has_no_early_error(problem):
    tau, r = np.linspace(0.5, 1, 6), np.linspace(0, 1, 21)
    exact = analytic.concentration(problem, tau, r)
    m = compare(exact + 0.01, exact, tau, r, problem)
    assert np.isnan(m["max_abs_early"]) and m["max_abs_late"] == pytest.approx(0.01)
