import pytest

from battery_pinn.problem import ParticleProblem


def test_scaled_numbers_worked_by_hand(problem):
    assert problem.diffusion_time == pytest.approx(1e-10 / 4e-14)          # 2500 s
    assert problem.t_max == pytest.approx(3000.0 / 2500.0)
    assert problem.c0 == pytest.approx(0.8)
    assert problem.beta == pytest.approx(1.5e-5 * 1e-5 / (4e-14 * 25000.0))  # 0.15


def test_mean_concentration_falls_at_three_beta_per_diffusion_time(problem):
    assert problem.mean_concentration(0.0) == pytest.approx(0.8)
    assert problem.mean_concentration(1.0) == pytest.approx(0.8 - 3 * 0.15 * 1.2)


def test_json_round_trip(problem, tmp_path):
    problem.save(tmp_path / "p.json")
    assert ParticleProblem.load(tmp_path / "p.json") == problem
