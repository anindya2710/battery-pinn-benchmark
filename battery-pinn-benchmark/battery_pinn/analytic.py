"""Exact solution for constant-flux diffusion out of a sphere.

For unit outward flux in scaled units (radius 1, diffusivity 1), the drop in
concentration from its initial value is (Crank, The Mathematics of Diffusion,
2nd ed., chapter 6)

    u(t, r) = 3t + r^2/2 - 3/10 - (2/r) sum_n exp(-a_n^2 t) sin(a_n r) / (a_n^2 sin a_n)

where a_n are the positive roots of tan(a) = a. The problem is linear, so for
scaled flux beta the concentration is c0 - beta * u.
"""
import numpy as np
from scipy.optimize import brentq


def eigenvalues(n_terms: int) -> np.ndarray:
    """First n positive roots of tan(a) = a; the k-th lies in (k pi, (k + 1/2) pi)."""
    f = lambda a: np.tan(a) - a
    return np.array([brentq(f, k * np.pi + 1e-9, (k + 0.5) * np.pi - 1e-9) for k in range(1, n_terms + 1)])


_ROOTS = eigenvalues(400)


def unit_response(t, r, roots: np.ndarray = _ROOTS) -> np.ndarray:
    """u(t, r) on the grid of scaled times t and radii r; shape (len(t), len(r)).

    400 terms are converged for t >= 1e-5; at t = 0 the value is exactly 0.
    """
    t = np.atleast_1d(np.asarray(t, dtype=float))[:, None, None]
    r = np.atleast_1d(np.asarray(r, dtype=float))[None, :, None]
    a = roots[None, None, :]
    # sin(a r)/r -> a as r -> 0
    r_safe = np.where(r == 0.0, 1.0, r)
    sin_over_r = np.where(r == 0.0, a, np.sin(a * r_safe) / r_safe)
    series = 2.0 * np.sum(np.exp(-a ** 2 * t) * sin_over_r / (a ** 2 * np.sin(a)), axis=-1)
    u = 3.0 * t[..., 0] + r[..., 0] ** 2 / 2.0 - 0.3 - series
    return np.where(t[..., 0] == 0.0, 0.0, u)


def concentration(problem, tau, r) -> np.ndarray:
    """Exact c/c_max at scaled times tau (0 to 1) and radii r (0 to 1)."""
    return problem.c0 - problem.beta * unit_response(np.asarray(tau) * problem.t_max, r)
