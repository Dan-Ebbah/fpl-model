"""Hyperparameters and scoring rules for the v2 model.

The half-lives were chosen walk-forward on GW5-9 of 2026-27 and checked on
GW10-12 (notebooks/gw13_independent.py). PR2 re-tunes them on earlier seasons
so the season being predicted never influences the choice.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class ScoringRules:
    """FPL points by element_type (1 GK, 2 DEF, 3 MID, 4 FWD), 2025-26 onward."""

    goal: dict[int, int] = field(default_factory=lambda: {1: 10, 2: 6, 3: 5, 4: 4})
    clean_sheet: dict[int, int] = field(default_factory=lambda: {1: 4, 2: 4, 3: 1, 4: 0})
    # defensive contributions needed for +2 (a GK can't earn it)
    dc_threshold: dict[int, int] = field(default_factory=lambda: {1: 99, 2: 10, 3: 12, 4: 12})
    assist: int = 3
    dc_points: int = 2


@dataclass(frozen=True)
class V2Params:
    hl_team: float = 4.0       # GWs: half-life of a team-match in the strength GLM
    hl_player: float = 6.0     # GWs: half-life of a player-match in the rate estimates
    ridge: float = 2.0         # shrinkage of attack/defence ratings toward average
    k_share: float = 3.0       # pseudo team-xG of on-pitch exposure behind the position prior
    k_min: float = 360.0       # pseudo minutes behind per-90 priors (bonus, saves, cards, points)
    k_start: float = 3.0       # pseudo starts behind minutes-when-starting and P(60+ | start)
    k_dc: float = 4.0          # pseudo 60-minute games behind the defensive-contribution hit rate
    # log λ' = a + b·log λ fitted walk-forward. Off: on GW6-12 it over-shrank (b 0.0-0.4) and
    # raised out-of-sample deviance 0.439 -> 0.444; the odds blend fixes the extremes instead.
    calibrate: bool = False
    cal_from_gw: int = 4       # first GW whose matches feed the walk-forward fits
    use_odds: bool = True      # blend bookmaker λ where odds exist (weight fitted walk-forward)
    sub_minutes_default: float = 20.0
    # drop matches missed while flagged out from the minutes model's features and training
    # (needs hist["unavailable"], see availability.mark_unavailable)
    mask_unavailable: bool = True


DEFAULT_PARAMS = V2Params()
DEFAULT_RULES = ScoringRules()
