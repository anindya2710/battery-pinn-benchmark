import pytest

from battery_pinn.problem import ParticleProblem


@pytest.fixture
def problem():
    """A problem with round numbers, independent of PyBaMM."""
    return ParticleProblem(radius=1e-5, diffusivity=4e-14, c_max=25000.0, c_initial=20000.0,
                           surface_flux=1.5e-5, duration=3000.0)


@pytest.fixture(scope="session")
def spm():
    """PyBaMM's solution at its default 20 cells; solved once per test session."""
    from battery_pinn.reference import solve_spm
    return solve_spm(n_r=20)
