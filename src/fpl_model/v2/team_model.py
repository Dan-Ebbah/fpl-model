"""Team strength: a weighted ridge Poisson GLM on team-match xG.

    log λ = c + home·h + attack[team] − defence[opp]

Recent matches weigh more (half-life `hl` gameweeks) and the ratings are
shrunk toward average (`ridge`). `walk_forward` replays the fit week by week
so later stages (calibration, the odds blend) can be fitted on genuinely
out-of-sample predictions.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


def team_matches(h: pd.DataFrame) -> pd.DataFrame:
    """One row per (fixture, team): the team's xG summed over its players."""
    t = h.groupby(["fixture", "gameweek", "tm", "opp", "was_home"], as_index=False)["expected_goals"].sum()
    return t.rename(columns={"expected_goals": "xg"})


@dataclass
class TeamRatings:
    teams: list[int]
    base: float
    home: float
    att: dict[int, float]
    dfn: dict[int, float]
    cal: tuple[float, float] = (0.0, 1.0)   # log λ' = a + b·log λ

    def raw(self, team, opp, home) -> np.ndarray:
        team, opp = np.atleast_1d(team), np.atleast_1d(opp)
        a = np.array([self.att.get(int(t), 0.0) for t in team])
        d = np.array([self.dfn.get(int(o), 0.0) for o in opp])
        return np.exp(self.base + self.home * np.asarray(home, float) + a - d)

    def predict(self, team, opp, home) -> np.ndarray:
        """Expected xG for `team` against `opp` (home=1/0), calibrated."""
        a, b = self.cal
        return np.exp(a + b * np.log(self.raw(team, opp, home)))

    __call__ = predict

    @property
    def base_lam(self) -> float:
        """λ of an average team at a neutral venue, on the calibrated scale."""
        a, b = self.cal
        return float(np.exp(a + b * self.base))


def fit_teams(h: pd.DataFrame, hl: float, ridge: float = 2.0, teams: list[int] | None = None,
              iters: int = 30) -> TeamRatings:
    """Fit the GLM on every team-match in `h` (decay measured from h's newest GW)."""
    t = team_matches(h)
    teams = sorted(teams if teams is not None else set(t["tm"]) | set(t["opp"]))
    tix = {tm: i for i, tm in enumerate(teams)}
    now = h["gameweek"].max()
    w = (0.5 ** ((now - t["gameweek"]) / hl)).values
    n, p = len(t), 2 + 2 * len(teams)
    X = np.zeros((n, p))
    X[:, 0] = 1
    X[:, 1] = t["was_home"].astype(float)
    X[np.arange(n), 2 + t["tm"].map(tix).values] = 1
    X[np.arange(n), 2 + len(teams) + t["opp"].map(tix).values] = -1
    y = t["xg"].values
    P = np.eye(p) * ridge
    P[0, 0] = P[1, 1] = 0
    b = np.zeros(p)
    b[0] = np.log(y.mean())
    for _ in range(iters):
        mu = np.exp(X @ b)
        g = X.T @ (w * (y - mu)) - P @ b
        H = X.T @ (X * (w * mu)[:, None]) + P
        b += np.linalg.solve(H, g)
    return TeamRatings(teams=teams, base=float(b[0]), home=float(b[1]),
                       att=dict(zip(teams, b[2:2 + len(teams)])), dfn=dict(zip(teams, b[2 + len(teams):])))


def walk_forward(h: pd.DataFrame, hl: float, ridge: float, teams: list[int], from_gw: int) -> pd.DataFrame:
    """Out-of-sample λ for every team-match from `from_gw` on: each GW predicted
    from a fit on earlier GWs only. Columns: fixture, gameweek, tm, opp,
    was_home, xg (actual), lam (raw, uncalibrated)."""
    t = team_matches(h)
    out = []
    for g in sorted(t.loc[t["gameweek"] >= from_gw, "gameweek"].unique()):
        past = h[h["gameweek"] < g]
        if past["gameweek"].nunique() < 3:
            continue
        r = fit_teams(past, hl, ridge, teams)
        wk = t[t["gameweek"] == g].copy()
        wk["lam"] = r.raw(wk["tm"].values, wk["opp"].values, wk["was_home"].values)
        out.append(wk)
    cols = ["fixture", "gameweek", "tm", "opp", "was_home", "xg", "lam"]
    return pd.concat(out, ignore_index=True)[cols] if out else pd.DataFrame(columns=cols)


def poisson_fit(X: np.ndarray, y: np.ndarray, offset: np.ndarray | None = None, l2: float = 0.0,
                iters: int = 50) -> np.ndarray:
    """Poisson regression y ~ exp(offset + X b) by Newton steps (y may be non-integer, e.g. xG)."""
    off = np.zeros(len(y)) if offset is None else offset
    b = np.zeros(X.shape[1])
    b[0] = np.log(max(y.mean(), 1e-6)) - off.mean() if X.shape[1] and np.allclose(X[:, 0], 1) else 0.0
    for _ in range(iters):
        mu = np.exp(off + X @ b)
        H = X.T @ (X * mu[:, None]) + l2 * np.eye(len(b))
        step = np.linalg.solve(H, X.T @ (y - mu) - l2 * b)
        b += step
        if np.abs(step).max() < 1e-10:
            break
    return b


def fit_calibration(pairs: pd.DataFrame, min_rows: int = 40) -> tuple[float, float]:
    """(a, b) in log λ' = a + b·log λ, by Poisson regression of actual xG on log λ.

    b < 1 pulls extreme predictions toward the middle, which is the
    overconfidence the GW13 style check found. Identity when there are too
    few out-of-sample rows to say anything.
    """
    if len(pairs) < min_rows:
        return 0.0, 1.0
    X = np.c_[np.ones(len(pairs)), np.log(pairs["lam"].values)]
    a, b = poisson_fit(X, pairs["xg"].values.astype(float))
    return float(a), float(b)


def team_form_table(r: TeamRatings, h: pd.DataFrame, short: dict[int, str]) -> pd.DataFrame:
    """The `Pipeline.team_form` frame the explainer and `fpl form` read, by short name.

    exp_xg is what an average attack would have produced against the
    opponents faced (attack rating set to 0); att_raw = xg / exp_xg is the
    unshrunk read and att_mult = e^attack the shrunk factor the model applies.
    The defence columns mirror it for xG conceded (below 1 is good).
    """
    t = team_matches(h)
    t = t.merge(t[["fixture", "tm", "xg"]].rename(columns={"tm": "opp", "xg": "xgc"}), on=["fixture", "opp"])
    t["exp_xg"] = np.exp(r.base + r.home * t["was_home"].astype(float) - t["opp"].map(r.dfn).fillna(0.0))
    t["exp_xgc"] = np.exp(r.base + r.home * (1 - t["was_home"].astype(float)) + t["opp"].map(r.att).fillna(0.0))
    g = t.groupby("tm").agg(games=("fixture", "nunique"), xg=("xg", "sum"), exp_xg=("exp_xg", "sum"),
                            xgc=("xgc", "sum"), exp_xgc=("exp_xgc", "sum"))
    g["att_raw"] = g["xg"] / g["exp_xg"]
    g["def_raw"] = g["xgc"] / g["exp_xgc"]
    g["att_mult"] = g.index.map(lambda tm: np.exp(r.att.get(tm, 0.0)))
    g["def_mult"] = g.index.map(lambda tm: np.exp(-r.dfn.get(tm, 0.0)))
    g.index = g.index.map(lambda tm: short[tm].upper())
    return g
