"""Assemble the v2 projection: one row per (player, upcoming fixture).

Everything is estimated from `hist`, the player-match rows the caller says
were known at the time; a backtest passes rows before the gameweek it
predicts, so nothing here can see the future.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .availability import availability
from .minutes import MinutesModel, selection_history
from .odds import blend, fit_blend
from .params import DEFAULT_PARAMS, DEFAULT_RULES, ScoringRules, V2Params
from .scoring import COMPONENTS, components
from .team_model import TeamRatings, fit_calibration, fit_teams, team_matches, walk_forward

RATE_COLS = ["expected_goals", "expected_assists", "expo", "minutes", "bonus", "saves", "yellow_cards", "total_points"]


@dataclass
class Projection:
    rows: pd.DataFrame                 # one per (code, fixture); see project()
    ratings: TeamRatings
    rates: pd.DataFrame                # one per player: shares, per-90s, minutes inputs
    params: V2Params
    now: int                           # newest gameweek in the history
    pairs: pd.DataFrame = field(default_factory=pd.DataFrame)   # walk-forward λ vs actual xG
    blend: dict = field(default_factory=lambda: {"w": 0.0, "alpha": 0.0, "n": 0})


def player_rates(h: pd.DataFrame, params: V2Params, rules: ScoringRules,
                 etype: pd.Series | None = None, extra_codes: pd.Index | None = None) -> tuple[pd.DataFrame, float]:
    """Per-player rates, decayed by `hl_player` and shrunk to the position.

    `extra_codes` adds players with no rows (new signings): with zero
    exposure every shrunk estimate collapses to its position prior. Returns
    (rates, mean minutes of a sub appearance).
    """
    now = int(h["gameweek"].max())
    h = h.copy()
    h["w"] = 0.5 ** ((now - h["gameweek"]) / params.hl_player)
    tmx = team_matches(h).set_index(["fixture", "tm"])["xg"]
    h["team_xg"] = tmx.reindex(pd.MultiIndex.from_arrays([h["fixture"], h["tm"]])).values
    h["expo"] = h["team_xg"] * h["minutes"] / 90  # team xG while he was on the pitch
    g = h.groupby("code")
    P = pd.DataFrame({"etype": g["etype"].first(), "tm": g["tm"].last()})
    for c in RATE_COLS:
        P[c] = (h[c] * h["w"]).groupby(h["code"]).sum()
    P["starts_season"] = g["starts"].sum()          # undecayed, for the explainer
    P["minutes_season"] = g["minutes"].sum()
    if extra_codes is not None:
        P = P.reindex(P.index.union(extra_codes))
        fill = RATE_COLS + ["starts_season", "minutes_season"]
        P[fill] = P[fill].fillna(0.0)
    if etype is not None:
        P["etype"] = etype.reindex(P.index).fillna(P["etype"])
    P = P[P["etype"].notna()].copy()
    P["etype"] = P["etype"].astype(int)
    seen = P["minutes"] > 0
    for c, out in [("expected_goals", "sh_xg"), ("expected_assists", "sh_xa")]:
        prior = P.groupby("etype")[c].transform("sum") / P.groupby("etype")["expo"].transform("sum")
        P[out] = (P[c] + params.k_share * prior) / (P["expo"] + params.k_share)
    for c, out in [("bonus", "bonus90"), ("saves", "saves90"), ("yellow_cards", "yel90"), ("total_points", "pts90")]:
        prior = P.groupby("etype")[c].transform("sum") / P.groupby("etype")["minutes"].transform("sum")
        P[out] = (P[c] + params.k_min * prior) / (P["minutes"] + params.k_min) * 90
    # minutes when starting, P(60+ | start), defensive-contribution hit rate
    st = h[h["starts"] > 0]
    gs = st.groupby("code")
    ns = gs.size().reindex(P.index).fillna(0)
    pos_m = st.groupby("etype")["minutes"].mean()
    pos_60 = (st["minutes"] >= 60).groupby(st["etype"]).mean()
    k = params.k_start
    P["m_start"] = (gs["minutes"].sum().reindex(P.index).fillna(0) + k * P["etype"].map(pos_m)) / (ns + k)
    P["q60"] = ((st["minutes"] >= 60).groupby(st["code"]).sum().reindex(P.index).fillna(0)
                + k * P["etype"].map(pos_60)) / (ns + k)
    p60 = h[h["minutes"] >= 60]
    hit = p60["defensive_contribution"] >= p60["etype"].map(rules.dc_threshold)
    pos_dc = hit.groupby(p60["etype"]).mean()
    n60 = hit.groupby(p60["code"]).size().reindex(P.index).fillna(0)
    P["dc"] = (hit.groupby(p60["code"]).sum().reindex(P.index).fillna(0) + params.k_dc * P["etype"].map(pos_dc)) / (n60 + params.k_dc)
    P["dc"] = P["dc"].fillna(0.0)
    P["seen"] = seen.reindex(P.index).fillna(False)
    subs = h[(h["starts"] == 0) & (h["minutes"] > 0)]["minutes"]
    m_sub = float(subs.mean()) if len(subs) else params.sub_minutes_default
    return P, m_sub


def _schedule(fixtures: pd.DataFrame) -> pd.DataFrame:
    f = fixtures.rename(columns={"event": "gameweek"})
    f = f[f["gameweek"].notna()]
    kick = pd.to_datetime(f["kickoff_time"], utc=True) if "kickoff_time" in f else pd.NaT
    f = f.assign(kickoff=kick)
    home = pd.DataFrame({"fixture": f["id"], "gw": f["gameweek"].astype(int), "kickoff": f["kickoff"],
                         "tm": f["team_h"].astype(int), "opp": f["team_a"].astype(int), "home": 1})
    away = home.assign(tm=f["team_a"].astype(int).values, opp=f["team_h"].astype(int).values, home=0)
    return pd.concat([home, away], ignore_index=True)


def _market_long(market: pd.DataFrame | None) -> pd.DataFrame:
    """fixture, lam_h, lam_a -> one row per (fixture, home flag) with that side's market λ."""
    if market is None or market.empty:
        return pd.DataFrame(columns=["fixture", "home", "lam_mkt"])
    h = market[["fixture", "lam_h"]].rename(columns={"lam_h": "lam_mkt"}).assign(home=1)
    a = market[["fixture", "lam_a"]].rename(columns={"lam_a": "lam_mkt"}).assign(home=0)
    return pd.concat([h, a], ignore_index=True)


def project(
    hist: pd.DataFrame, fixtures: pd.DataFrame, players: pd.DataFrame | None = None,
    params: V2Params = DEFAULT_PARAMS, rules: ScoringRules = DEFAULT_RULES,
    teams: list[int] | None = None, market: pd.DataFrame | None = None,
    asof: pd.Timestamp | None = None, first_gw: int | None = None,
) -> Projection:
    """Expected points per (player, fixture) for `fixtures`, from `hist` only.

    hist      canonical player-match rows (sources.season.load_player_matches), cut
              to what was known at the deadline
    fixtures  fixtures to project: id, event|gameweek, team_h, team_a, kickoff_time
    players   optional, indexed by code: team (current club), etype, status,
              chance, news. With it, players are projected for their current
              club, new signings get position priors, and availability is
              applied per fixture. Without it the projection is the bare
              notebook model (club = last club played for, everyone available).
    market    optional bookmaker λ by fixture (fixture, lam_h, lam_a), past and
              upcoming: past rows fit the blend weight, upcoming rows get blended.

    Row columns: code, fixture, gw, kickoff, tm, opp, home, lam_for,
    lam_against, p_start, p_sub, avail, mins, xp1 (before availability), xp,
    xp_if_start, c_<component> (after availability), form_x, plus the rates.
    """
    now = int(hist["gameweek"].max())
    sched = _schedule(fixtures)
    teams = sorted(set(teams) if teams is not None else set(sched["tm"]) | set(hist["tm"]) | set(hist["opp"]))
    ratings = fit_teams(hist, params.hl_team, params.ridge, teams)

    pairs = pd.DataFrame()
    blend_info = {"w": 0.0, "alpha": 0.0, "n": 0}
    if params.calibrate or (params.use_odds and market is not None):
        pairs = walk_forward(hist, params.hl_team, params.ridge, teams, params.cal_from_gw)
        if params.calibrate:
            ratings.cal = fit_calibration(pairs)
        a, b = ratings.cal
        pairs["lam_cal"] = np.exp(a + b * np.log(pairs["lam"])) if len(pairs) else []
    mk = _market_long(market if params.use_odds else None)
    if len(mk) and len(pairs):
        pm = pairs.assign(home=pairs["was_home"].astype(int)).merge(mk, on=["fixture", "home"], how="left")
        pairs = pm
        w, alpha, _ = fit_blend(pm["lam_cal"], pm["lam_mkt"], pm["xg"])
        blend_info = {"w": w, "alpha": alpha, "n": int(pm["lam_mkt"].notna().sum())}

    etype = players["etype"] if players is not None and "etype" in players else None
    extra = players.index if players is not None else None
    P, m_sub = player_rates(hist, params, rules, etype=etype, extra_codes=extra)
    sel = selection_history(hist) if params.mask_unavailable else hist
    P = P.join(MinutesModel.fit(sel).next_match(sel, P.index))
    if players is not None and "team" in players:
        P["tm"] = players["team"].reindex(P.index).fillna(P["tm"])
    P = P[P["tm"].notna()].copy()
    P["tm"] = P["tm"].astype(int)

    sched["lam_for"] = ratings(sched["tm"].values, sched["opp"].values, sched["home"].values)
    sched["lam_against"] = ratings(sched["opp"].values, sched["tm"].values, 1 - sched["home"].values)
    if len(mk) and blend_info["n"]:
        own = sched.merge(mk, on=["fixture", "home"], how="left")["lam_mkt"].values
        opp = sched.assign(home=1 - sched["home"]).merge(mk, on=["fixture", "home"], how="left")["lam_mkt"].values
        sched["lam_mkt_for"], sched["lam_mkt_against"] = own, opp
        sched["lam_for"] = blend(sched["lam_for"], own, blend_info["w"], blend_info["alpha"])
        sched["lam_against"] = blend(sched["lam_against"], opp, blend_info["w"], blend_info["alpha"])

    M = P.rename_axis("code").reset_index().merge(sched, on="tm")
    comp, mins = components(M, ratings.base_lam, m_sub, rules)
    if_start, _ = components(M, ratings.base_lam, m_sub, rules, p_start=1.0, p_sub=0.0)
    M["xp1"] = comp.sum(axis=1)
    M["xp_if_start"] = if_start.sum(axis=1)
    M["mins"] = mins
    M["form_x"] = M["pts90"] * mins / 90
    if players is not None and "status" in players:
        asof = asof if asof is not None else pd.Timestamp.now(tz="UTC")
        M["avail"] = availability(players, M, first_gw if first_gw is not None else int(M["gw"].min()), asof).values
    else:
        M["avail"] = 1.0
    for c in COMPONENTS:
        M[f"c_{c}"] = comp[c] * M["avail"]
    M["xp"] = M["xp1"] * M["avail"]
    return Projection(rows=M, ratings=ratings, rates=P, params=params, now=now, pairs=pairs, blend=blend_info)
