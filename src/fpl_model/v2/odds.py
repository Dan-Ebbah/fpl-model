"""Bookmaker odds -> each team's expected goals, and the blend with the GLM.

The market prices things the xG model can't see: team news, rotation,
motivation, style match-ups. From the 1X2 and over/under 2.5 prices we back
out the two Poisson means that reproduce them, then blend them with the
model's λ on the log scale. The blend weight is fitted walk-forward on
realised team xG, so the market only gets the weight it has earned.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

LAM_MIN, LAM_MAX = 0.15, 5.0
_K = np.arange(0, 16)
_LOG_FACT = np.array([np.sum(np.log(np.arange(1, k + 1))) for k in _K])
_TOT = np.add.outer(_K, _K)


def devig(*odds: float) -> np.ndarray:
    """Decimal odds of one market -> probabilities with the margin removed (proportional)."""
    inv = 1 / np.asarray(odds, float)
    return inv / inv.sum()


def outcome_probs(lam_h: float, lam_a: float) -> np.ndarray:
    """[P(home win), P(draw), P(away win), P(over 2.5)] for independent Poissons."""
    ph = np.exp(_K * np.log(lam_h) - lam_h - _LOG_FACT)
    pa = np.exp(_K * np.log(lam_a) - lam_a - _LOG_FACT)
    m = np.outer(ph, pa)
    return np.array([np.tril(m, -1).sum(), np.trace(m), np.triu(m, 1).sum(), m[_TOT >= 3].sum()])


def invert(p_h: float, p_d: float, p_a: float, p_over: float | None = None, iters: int = 40) -> tuple[float, float, float]:
    """(λ_home, λ_away, max abs residual) matching the market by least squares.

    Three equations (H, D/A and O2.5; the 1X2 three sum to 1) for two
    unknowns when the over/under price is there, two without it. Solved by
    Gauss-Newton in log λ with a numerical Jacobian; λ clamped to [0.15, 5].
    """
    use_ou = p_over is not None and np.isfinite(p_over)
    target = np.array([p_h, p_d, p_a] + ([p_over] if use_ou else []))
    k = len(target)
    # start: total goals from O/U if present, supremacy from H - A
    x = np.log([1.4, 1.1])
    for _ in range(iters):
        f = outcome_probs(*np.exp(x))[:k] - target
        J = np.empty((k, 2))
        for j in range(2):
            e = np.zeros(2)
            e[j] = 1e-6
            J[:, j] = (outcome_probs(*np.exp(x + e))[:k] - outcome_probs(*np.exp(x))[:k]) / 1e-6
        step = np.linalg.lstsq(J, f, rcond=None)[0]
        x = np.clip(x - step, np.log(LAM_MIN), np.log(LAM_MAX))
        if np.abs(step).max() < 1e-9:
            break
    res = outcome_probs(*np.exp(x))[:k] - target
    return float(np.exp(x[0])), float(np.exp(x[1])), float(np.abs(res).max())


def market_lambdas(odds: pd.DataFrame) -> pd.DataFrame:
    """Per row of football-data odds (pre-match, non-closing): lam_h, lam_a, resid, ok.

    Uses the market average (Avg*) and falls back to Bet365 where the
    average is missing. Rows with no usable 1X2 price get ok=False.
    """
    def col(name: str) -> pd.Series:
        for c in (f"Avg{name}", f"B365{name}"):
            if c in odds and odds[c].notna().any():
                return pd.to_numeric(odds[c], errors="coerce")
        return pd.Series(np.nan, index=odds.index)

    h, d, a, o, u = col("H"), col("D"), col("A"), col(">2.5"), col("<2.5")
    rows = []
    for i in odds.index:
        if not all(np.isfinite([h[i], d[i], a[i]])) or min(h[i], d[i], a[i]) <= 1.0:
            rows.append((np.nan, np.nan, np.nan, False))
            continue
        ph, pd_, pa = devig(h[i], d[i], a[i])
        po = devig(o[i], u[i])[0] if np.isfinite(o[i]) and np.isfinite(u[i]) and min(o[i], u[i]) > 1 else None
        lh, la, r = invert(ph, pd_, pa, po)
        rows.append((lh, la, r, True))
    return pd.DataFrame(rows, index=odds.index, columns=["lam_h", "lam_a", "resid", "ok"])


def blend(lam_model, lam_market, w: float, alpha: float) -> np.ndarray:
    """exp(α + (1−w)·log λ_model + w·log λ_market); the model alone where the market is missing."""
    lm = np.asarray(lam_model, float)
    lk = np.asarray(lam_market, float)
    mixed = np.exp(alpha + (1 - w) * np.log(lm) + w * np.log(np.where(np.isfinite(lk), lk, 1.0)))
    return np.where(np.isfinite(lk), mixed, lm)


def poisson_deviance(y, mu) -> float:
    y, mu = np.asarray(y, float), np.asarray(mu, float)
    ylogy = np.where(y > 0, y * np.log(np.where(y > 0, y, 1) / mu), 0.0)
    return float(2 * np.mean(ylogy - (y - mu)))


def fit_blend(lam_model, lam_market, y, min_rows: int = 60) -> tuple[float, float, pd.DataFrame]:
    """(w, α, deviance by w) minimising Poisson deviance against realised team xG.

    w on a 0.05 grid in [0, 1]; for each w, α has a closed form (the Poisson
    MLE of a common multiplier). w = 0, α = 0 when there are too few rows.
    """
    lm, lk, y = (np.asarray(v, float) for v in (lam_model, lam_market, y))
    ok = np.isfinite(lk) & np.isfinite(lm) & np.isfinite(y)
    lm, lk, y = lm[ok], lk[ok], y[ok]
    if len(y) < min_rows:
        return 0.0, 0.0, pd.DataFrame(columns=["w", "alpha", "deviance"])
    rows = []
    for w in np.round(np.arange(0, 1.0001, 0.05), 2):
        core = np.exp((1 - w) * np.log(lm) + w * np.log(lk))
        alpha = float(np.log(y.sum() / core.sum()))
        rows.append((w, alpha, poisson_deviance(y, core * np.exp(alpha))))
    grid = pd.DataFrame(rows, columns=["w", "alpha", "deviance"])
    best = grid.loc[grid["deviance"].idxmin()]
    return float(best["w"]), float(best["alpha"]), grid
