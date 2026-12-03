"""PyBaMM's single particle model as the established-solver reference."""
import time
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .problem import ParticleProblem

# PyBaMM's default parameter set for its single particle model (Marquis et al., 2019),
# named explicitly so that a change of default in PyBaMM cannot change the problem.
PARAMETER_SET = "Marquis2019"


@dataclass
class PybammSolution:
    problem: ParticleProblem
    tau: np.ndarray            # scaled time, shape (n_t,)
    r: np.ndarray              # scaled radius of the cell centres, shape (n_r,)
    r_edges: np.ndarray        # scaled radius of the cell edges, shape (n_r + 1,), from 0 to 1
    c: np.ndarray              # c/c_max averaged over each cell, shape (n_t, n_r)
    c_surface: np.ndarray      # c/c_max at the surface, shape (n_t,)
    solve_seconds: float
    n_r: int


def parameters():
    """A fresh copy of the parameter set (PyBaMM's ParameterValues are mutable)."""
    import pybamm

    return pybamm.ParameterValues(PARAMETER_SET)


def solve_spm(n_r: int = 20, duration: float = 3600.0, n_times: int = 121) -> PybammSolution:
    """Solve PyBaMM's SPM and extract the negative particle at n_times evenly spaced times.

    n_r is the number of finite-volume cells in the particle (PyBaMM's default is 20).
    Raises ValueError if the problem is not the one the PINN solves: diffusivity
    must not depend on concentration, the surface flux must be constant, and the
    discharge must run for the whole duration.
    """
    import pybamm

    model = pybamm.lithium_ion.SPM()
    params = parameters()
    var_pts = {"x_n": 5, "x_s": 5, "x_p": 5, "r_n": n_r, "r_p": n_r}
    sim = pybamm.Simulation(model, parameter_values=params, var_pts=var_pts)
    start = time.perf_counter()
    # Without t_interp, current PyBaMM returns every adaptive time step, not the requested grid.
    sol = sim.solve([0.0, duration], t_interp=np.linspace(0.0, duration, n_times))
    solve_seconds = time.perf_counter() - start

    t = sol["Time [s]"].entries
    if t[-1] < duration * (1 - 1e-9):
        raise ValueError(f"PyBaMM stopped at {t[-1]:.0f} s, before the end of the discharge ({duration:.0f} s)")

    c_max = params["Maximum concentration in negative electrode [mol.m-3]"]
    c_init = params["Initial concentration in negative electrode [mol.m-3]"]
    radius = params["Negative particle radius [m]"]
    temperature = params["Ambient temperature [K]"]      # the model is isothermal at this temperature
    d_fun = params["Negative particle diffusivity [m2.s-1]"]
    d_values = [params.evaluate(d_fun(pybamm.Scalar(s), pybamm.Scalar(temperature))) for s in (0.1, 0.5, 0.9)]
    if max(d_values) - min(d_values) > 1e-9 * max(d_values):
        raise ValueError(f"diffusivity depends on concentration: {d_values}")

    # Flux at the particle's cell edges; the last edge is the surface.
    flux = sol["X-averaged negative particle flux [mol.m-2.s-1]"].entries[-1]
    if np.ptp(flux) > 1e-9 * abs(flux.mean()):
        raise ValueError("surface flux is not constant")

    problem = ParticleProblem(radius=float(radius), diffusivity=float(d_values[0]), c_max=float(c_max),
                              c_initial=float(c_init), surface_flux=float(flux.mean()), duration=float(duration))

    c = sol["X-averaged negative particle concentration [mol.m-3]"].entries   # (n_r, n_t)
    r = sol["r_n [m]"].entries[:, 0, 0]                                          # (n_r, n_x, n_t) -> cell centres
    edges = np.asarray(sim.mesh["negative particle"].edges, dtype=float)
    c_surf = sol["X-averaged negative particle surface concentration [mol.m-3]"].entries
    return PybammSolution(problem=problem, tau=t / duration, r=r / radius, r_edges=edges / radius,
                          c=c.T / c_max, c_surface=c_surf / c_max, solve_seconds=solve_seconds, n_r=n_r)


@lru_cache(maxsize=1)
def _ocp_parameters():
    return parameters()


def negative_ocp(stoichiometry: np.ndarray) -> np.ndarray:
    """Open-circuit potential of the negative electrode (V) in the same parameter set."""
    import pybamm

    params = _ocp_parameters()
    u = params["Negative electrode OCP [V]"]
    return np.ravel(params.evaluate(u(pybamm.Vector(np.asarray(stoichiometry, dtype=float)))))
