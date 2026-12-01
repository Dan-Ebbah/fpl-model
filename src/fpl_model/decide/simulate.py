"""Monte Carlo of gameweek points: how likely an option is to beat another.

Each player-gameweek score is a shifted gamma (FPL points have a long right
tail and a floor near −1) with mean = the projection and variance
a + b·xp per position, fitted on the backtest's residuals. Every club-
gameweek gets a shared multiplicative shock, so teammates move together.
Options are compared on common random numbers: the same draws for every
squad, so differences are paired.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .lineup import best_xi

DEFAULT_VAR = {"GK": (1.0, 1.0), "DEF": (1.0, 1.5), "MID": (1.0, 2.0), "FWD": (1.0, 2.0)}
MIN_A, MIN_B = 0.3, 0.5
TEAM_SIGMA = 0.25


@dataclass
class VarianceModel:
    by_pos: dict[str, tuple[float, float]] = field(default_factory=lambda: dict(DEFAULT_VAR))
    source: str = "default"

    @classmethod
    def fit(cls, rows: pd.DataFrame) -> VarianceModel:
        """Residual² = a + b·xp per position, by least squares (rows: POS, xp, points)."""
        if rows.empty:
            return cls()
        out = {}
        for pos, d in rows.groupby("POS"):
            X = np.c_[np.ones(len(d)), d["xp"].clip(lower=0)]
            a, b = np.linalg.lstsq(X, (d["points"] - d["xp"]) ** 2, rcond=None)[0]
            out[pos] = (max(float(a), MIN_A), max(float(b), MIN_B))
        return cls({**DEFAULT_VAR, **out}, source=f"backtest residuals, {len(rows)} player-gameweeks")


class Simulator:
    """Draws for a fixed set of players over a set of gameweeks, then scores squads on them."""

    def __init__(self, xp: pd.DataFrame, club: Mapping[int, str], pos: Mapping[int, str],
                 var: VarianceModel, n: int = 10_000, seed: int = 0, sigma_team: float = TEAM_SIGMA):
        rng = np.random.default_rng(seed)
        self.codes = list(xp.index)
        self.col = {c: i for i, c in enumerate(self.codes)}
        self.xp, self.pos, self.n = xp, pos, n
        clubs = np.array([club[c] for c in self.codes])
        ids, idx = np.unique(clubs, return_inverse=True)
        a = np.array([var.by_pos[pos[c]][0] for c in self.codes])
        b = np.array([var.by_pos[pos[c]][1] for c in self.codes])
        self.draws: dict[int, np.ndarray] = {}
        for g in xp.columns:
            mu = xp[g].clip(lower=0.05).values
            shock = np.exp(sigma_team * rng.standard_normal((n, len(ids))) - sigma_team ** 2 / 2)[:, idx]
            m = mu * shock + 1.0                       # shift so the floor is −1
            v = a + b * mu
            d = rng.gamma(m ** 2 / v, v / m) - 1.0
            d *= (mu > 0.06)                           # projected ~0 (out): scores 0
            self.draws[int(g)] = d.astype(np.float32)

    def points(self, squad: Sequence[int], gws: Sequence[int]) -> np.ndarray:
        """Simulated XI + captain points over `gws`; XI and captain picked from xp before the draw."""
        tot = np.zeros(self.n, dtype=np.float64)
        for g in gws:
            v = {c: float(self.xp.at[c, g]) for c in squad}
            xi, cap, _, _ = best_xi(squad, v, self.pos)
            D = self.draws[int(g)]
            tot += D[:, [self.col[c] for c in xi]].sum(axis=1) + D[:, self.col[cap]]
        return tot

    def player(self, code: int, gw: int) -> np.ndarray:
        return self.draws[int(gw)][:, self.col[code]]
