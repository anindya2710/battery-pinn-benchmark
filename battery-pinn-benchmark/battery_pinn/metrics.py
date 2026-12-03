"""Error measures against a reference solution on a common grid."""
import numpy as np
from scipy.integrate import simpson

from .problem import ParticleProblem


def volume_average(c: np.ndarray, r: np.ndarray) -> np.ndarray:
    """Volume average over a sphere of radius 1: 3 * integral of c r^2 dr, per time row (Simpson's rule).

    r must run from 0 to 1; on points that stop short of either end the integral is incomplete.
    """
    return 3.0 * simpson(c * r[None, :] ** 2, x=r, axis=1)


def cell_average(c: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Volume average over a sphere of radius 1 of finite-volume cell values, per time row.

    edges are the cell edges from 0 to 1; cell i holds the fraction edges[i+1]^3 - edges[i]^3
    of the volume, so the result is exact for the cell averages a finite-volume solver keeps.
    """
    edges = np.asarray(edges, dtype=float)
    if not (np.isclose(edges[0], 0.0) and np.isclose(edges[-1], 1.0)):
        raise ValueError("cell edges must run from 0 to 1")
    return c @ np.diff(edges ** 3)


def _max_abs(a: np.ndarray) -> float:
    """Largest absolute value, or NaN for an empty selection (no times on that side of the split)."""
    return float(np.abs(a).max()) if a.size else float("nan")


def compare(pred: np.ndarray, ref: np.ndarray, tau: np.ndarray, r: np.ndarray,
            problem: ParticleProblem, ocp=None, early: float = 0.1, edges=None, surface=None) -> dict:
    """Summary errors of pred against ref; both are c/c_max of shape (len(tau), len(r)).

    ocp, if given, maps surface c/c_max to the negative electrode's open-circuit
    potential, so the surface error can be read in millivolts.

    For a finite-volume solution such as PyBaMM's, whose columns are cell centres rather
    than points from 0 to 1, pass edges (the cell edges) so that the mass balance uses the
    cell volumes, and surface=(pred_surface, ref_surface) so that the surface errors are
    taken at the surface rather than at the last cell centre.

    The early and late errors are split at tau = early; if no time falls on one side,
    that measure is NaN.
    """
    err = pred - ref
    if surface is None:
        pred_surface, ref_surface = pred[:, -1], ref[:, -1]
    else:
        pred_surface, ref_surface = (np.asarray(s, dtype=float) for s in surface)
    surface_err = np.abs(pred_surface - ref_surface)
    mean = volume_average(pred, r) if edges is None else cell_average(pred, edges)
    out = {
        "relative_l2": float(np.linalg.norm(err) / np.linalg.norm(ref)),
        "max_abs": float(np.abs(err).max()),
        "surface_max_abs": float(surface_err.max()),
        "surface_end_abs": float(surface_err[-1]),
        "max_abs_early": _max_abs(err[tau < early]),
        "max_abs_late": _max_abs(err[tau >= early]),
        "mass_balance_max_abs": float(np.abs(mean - problem.mean_concentration(tau)).max()),
    }
    if ocp is not None:
        out["surface_ocp_max_mV"] = float(1e3 * np.abs(ocp(pred_surface) - ocp(ref_surface)).max())
    return out
