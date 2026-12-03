import numpy as np
import pytest

from battery_pinn import analytic


def test_eigenvalues_solve_tan_a_equals_a():
    a = analytic.eigenvalues(50)
    assert np.allclose(np.tan(a), a, rtol=1e-8)
    assert a[0] == pytest.approx(4.4934, abs=1e-4)      # first root, a standard value
    assert np.all(np.diff(a) > 0)


def test_zero_at_the_start():
    assert np.all(analytic.unit_response(0.0, np.linspace(0, 1, 11)) == 0.0)
    assert np.abs(analytic.unit_response(1e-5, np.linspace(0, 0.8, 9))).max() < 1e-6


def test_unit_gradient_at_the_surface_and_zero_at_the_centre():
    h = 1e-6
    for t in (0.05, 0.3, 1.0):
        surface = (analytic.unit_response(t, 1.0) - analytic.unit_response(t, 1.0 - h)) / h
        centre = (analytic.unit_response(t, h) - analytic.unit_response(t, 0.0)) / h
        assert surface.item() == pytest.approx(1.0, abs=1e-4)
        assert abs(centre.item()) < 1e-4


def test_mass_balance():
    # Unit outward flux through area 4 pi removes 3 per unit time from the average.
    r = np.linspace(0, 1, 2001)
    for t in (0.1, 0.5, 1.4):
        u = analytic.unit_response(t, r)[0]
        assert 3.0 * np.trapezoid(u * r ** 2, r) == pytest.approx(3.0 * t, rel=1e-5)


def test_satisfies_the_diffusion_equation():
    t, r, h = 0.4, np.linspace(0.2, 0.9, 8), 1e-4
    u_t = (analytic.unit_response(t + h, r) - analytic.unit_response(t - h, r))[0] / (2 * h)
    u0, up, um = (analytic.unit_response(t, x)[0] for x in (r, r + h, r - h))
    u_rr = (up - 2 * u0 + um) / h ** 2
    u_r = (up - um) / (2 * h)
    assert np.allclose(u_t, u_rr + 2 * u_r / r, atol=1e-4)


def test_concentration_scales_with_beta(problem):
    c = analytic.concentration(problem, np.array([0.0, 1.0]), np.array([0.0, 1.0]))
    assert c[0] == pytest.approx([problem.c0, problem.c0])
    assert np.all(c[1] < problem.c0)
