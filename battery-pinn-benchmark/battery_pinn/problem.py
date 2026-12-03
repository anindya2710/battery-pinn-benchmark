"""The diffusion problem in physical units, and its scaled form.

Inside one spherical particle of the negative electrode, lithium diffuses as

    dc/dt = D * (1/r^2) * d/dr (r^2 dc/dr),      0 < r < R
    dc/dr = 0                                    at r = 0   (symmetry)
    -D dc/dr = N                                 at r = R   (constant outward flux)
    c = c_0                                      at t = 0

With r' = r/R, t' = t D/R^2 and c' = c/c_max this becomes

    dc'/dt' = (1/r'^2) d/dr' (r'^2 dc'/dr'),   dc'/dr' = -beta at r' = 1,

so the whole problem is set by three numbers: c_0/c_max, beta = N R/(D c_max),
and the scaled duration t'_max = t_end D/R^2. The network sees time as
tau = t'/t'_max, so both of its inputs run from 0 to 1.
"""
import json
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class ParticleProblem:
    radius: float            # m
    diffusivity: float       # m2/s
    c_max: float             # mol/m3
    c_initial: float         # mol/m3
    surface_flux: float      # mol/m2/s, positive out of the particle
    duration: float          # s

    @property
    def diffusion_time(self) -> float:
        """R^2/D in seconds: the time scale of the problem."""
        return self.radius ** 2 / self.diffusivity

    @property
    def t_max(self) -> float:
        """Duration in units of the diffusion time."""
        return self.duration / self.diffusion_time

    @property
    def c0(self) -> float:
        """Initial concentration as a fraction of c_max."""
        return self.c_initial / self.c_max

    @property
    def beta(self) -> float:
        """Scaled surface gradient: dc'/dr' = -beta at the surface."""
        return self.surface_flux * self.radius / (self.diffusivity * self.c_max)

    def mean_concentration(self, tau):
        """Exact volume-averaged c/c_max at scaled time tau (mass balance)."""
        return self.c0 - 3.0 * self.beta * self.t_max * tau

    def to_dict(self) -> dict:
        d = asdict(self)
        d.update(diffusion_time=self.diffusion_time, t_max=self.t_max, c0=self.c0, beta=self.beta)
        return d

    def save(self, path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2) + "\n")

    @classmethod
    def load(cls, path) -> "ParticleProblem":
        d = json.loads(Path(path).read_text())
        return cls(**{k: d[k] for k in cls.__dataclass_fields__})
