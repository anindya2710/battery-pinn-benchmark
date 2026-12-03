import numpy as np
import pytest

from battery_pinn import analytic

pytest.importorskip("pybamm")


def test_radius_is_one_value_per_cell(spm):
    # The first version took r_n[j, 0], which is a whole row over time, and wrote
    # arrays into the radius column. Each radius must be a single number.
    assert spm.r.shape == (20,)
    assert spm.c.shape == (len(spm.tau), 20)
    assert np.all(np.diff(spm.r) > 0) and 0 < spm.r[0] and spm.r[-1] < 1


def test_solution_is_on_the_requested_time_grid(spm):
    # Without t_interp PyBaMM returns its adaptive steps (over a thousand) instead.
    assert spm.tau.shape == (121,) and spm.c_surface.shape == (121,)
    assert np.allclose(spm.tau, np.linspace(0, 1, 121))


def test_pybamm_conserves_mass_in_its_cells(spm):
    from battery_pinn.metrics import cell_average
    assert spm.r_edges.shape == (21,) and spm.r_edges[0] == 0 and spm.r_edges[-1] == pytest.approx(1.0)
    assert np.all((spm.r_edges[:-1] < spm.r) & (spm.r < spm.r_edges[1:]))
    error = cell_average(spm.c, spm.r_edges) - spm.problem.mean_concentration(spm.tau)
    assert np.abs(error).max() < 1e-8


def test_problem_matches_pybamm_defaults(spm):
    p = spm.problem
    assert p.c0 == pytest.approx(0.8, abs=1e-3)
    assert p.beta == pytest.approx(0.1418, abs=1e-3)
    assert p.t_max == pytest.approx(1.404, abs=1e-2)


def test_pybamm_agrees_with_the_exact_solution(spm):
    exact = analytic.concentration(spm.problem, spm.tau, spm.r)
    assert np.abs(spm.c - exact).max() < 1e-3
    assert np.abs(spm.c_surface[-1] - analytic.concentration(spm.problem, [1.0], [1.0])[0, 0]) < 1e-3


def test_negative_ocp_is_in_volts():
    from battery_pinn.reference import negative_ocp
    v = negative_ocp(np.array([0.2, 0.8]))
    assert v.shape == (2,) and np.all((v > 0.0) & (v < 1.0))


def test_finer_mesh_is_closer_to_the_exact_solution(spm):
    from battery_pinn.reference import solve_spm
    fine = solve_spm(n_r=100)
    err = lambda s: np.linalg.norm(s.c - analytic.concentration(s.problem, s.tau, s.r)) / np.linalg.norm(s.c)
    assert err(fine) < err(spm) / 5
