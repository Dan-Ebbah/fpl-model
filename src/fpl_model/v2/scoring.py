"""The FPL scoring rules applied to expected inputs, category by category."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .params import DEFAULT_RULES, ScoringRules

_K = np.arange(0, 30)
_LOG_FACT = np.array([np.sum(np.log(np.arange(1, k + 1))) for k in _K])

COMPONENTS = ["app", "goals", "assists", "cs", "gc", "saves", "bonus", "dc", "cards"]


def e_floor(lam, d: int) -> np.ndarray:
    """E[floor(X/d)] for X ~ Poisson(lam), vectorised (exact to 30 events)."""
    lam = np.asarray(lam, float)[..., None]
    pmf = np.exp(_K * np.log(np.maximum(lam, 1e-12)) - lam - _LOG_FACT)
    return (pmf * (_K // d)).sum(-1)


def components(M: pd.DataFrame, base_lam: float, sub_minutes: float,
               rules: ScoringRules = DEFAULT_RULES, p_start=None, p_sub=None) -> tuple[pd.DataFrame, pd.Series]:
    """(expected points per scoring category, expected minutes) for each row of `M`.

    `M` carries the player's rates (sh_xg, sh_xa, m_start, q60, saves90,
    bonus90, yel90, dc, etype) and the fixture's lam_for / lam_against.
    `p_start` / `p_sub` default to M's columns; passing p_start=1, p_sub=0
    gives the if-he-starts values the explainer shows.

    - goals / assists: on-pitch share x team λ x expected minutes / 90
    - clean sheet: P(60+) x e^(−λ against over his minutes when starting)
    - goals conceded: −E[⌊X/2⌋] for a starting GK/DEF
    - saves: ⌊S/3⌋ with saves scaled to the opponent's λ relative to average
    """
    et = M["etype"]
    ps = M["p_start"] if p_start is None else p_start
    pb = (M["p_sub"] * (1 - M["p_start"])) if p_sub is None else p_sub
    mins = ps * M["m_start"] + pb * sub_minutes
    p60 = ps * M["q60"]
    la_on = M["lam_against"] * M["m_start"] / 90
    saves_lam = M["saves90"] * M["m_start"] / 90 * M["lam_against"] / base_lam
    return pd.DataFrame({
        "app": ps * (M["q60"] * 2 + (1 - M["q60"])) + pb,
        "goals": et.map(rules.goal) * M["sh_xg"] * M["lam_for"] * mins / 90,
        "assists": rules.assist * M["sh_xa"] * M["lam_for"] * mins / 90,
        "cs": et.map(rules.clean_sheet) * p60 * np.exp(-la_on),
        "gc": -np.where(et <= 2, ps * e_floor(la_on, 2), 0.0),
        "saves": np.where(et == 1, ps * e_floor(saves_lam, 3), 0.0),
        "bonus": M["bonus90"] * mins / 90,
        "dc": np.where(et == 1, 0.0, rules.dc_points * M["dc"] * p60),
        "cards": -M["yel90"] * mins / 90,
    }, index=M.index), mins
