"""v2 projection -> the PPts-shaped frame every consumer already reads.

PPts is one row per (player, gw, fixture slot). Its scoring-category columns
are *if-he-starts* values: the explainer reconstructs each category's
expected points as `column x Start % x H/A` and reports whatever is left of
TRUE TOTAL as "minutes". So here H/A is 1 (home advantage is already inside
λ) and each category column is the v2 component divided by Start %, which
makes that reconstruction exact.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..fixtures import NO_FIXTURE, build_fixture_slots, opponent_grid
from ..rules import ELEMENT_TYPE_POS
from .project import Projection
from .scoring import COMPONENTS

# PPts category column <- v2 component (explain.CATEGORIES reads these numbers)
CATEGORY_OF = {"2": "app", "3": "saves", "4": "cards", "6": "bonus", "7": "assists", "8": "goals",
               "9": "cs", "10": "gc", "11": "dc"}
CATEGORY_COLS = ["2", "3", "4", "5", "6", "7", "8", "9", "10", "11"]
PPTS_COLS = (["Code", "FPL_Name", "TEAM", "POS", "POS2", "gw", "slot", "VS", "H/A"] + CATEGORY_COLS
             + ["CS%", "% 2+ GC", "Start %", "IF NOT START TOTAL", "exp_goals", "exp_assists",
                "IF START TOTAL", "TRUE TOTAL"])


def fixture_slots(fixtures_raw: list[dict]) -> dict[tuple[int, int], int]:
    """(fixture id, team id) -> slot, numbered exactly as fixtures.build_fixture_slots does."""
    out, counter = {}, {}
    for f in fixtures_raw:
        if f.get("event") is None or pd.isna(f.get("event")):
            continue
        gw = int(f["event"])
        for team in (int(f["team_h"]), int(f["team_a"])):
            counter[(team, gw)] = counter.get((team, gw), 0) + 1
            out[(int(f["id"]), team)] = counter[(team, gw)]
    return out


def player_meta(boot: dict) -> pd.DataFrame:
    """code -> FPL_Name, TEAM (short name, upper case), POS."""
    short = {t["id"]: t["short_name"] for t in boot["teams"]}
    els = pd.DataFrame(boot["elements"])
    return pd.DataFrame({"Code": els["code"].astype(int), "FPL_Name": els["web_name"],
                         "TEAM": els["team"].map(short).str.upper(),
                         "POS": els["element_type"].map(ELEMENT_TYPE_POS)})


def _safe_div(a: pd.Series, b: pd.Series) -> pd.Series:
    return (a / b.where(b > 1e-6)).fillna(0.0)


def to_ppts(proj: Projection, boot: dict, fixtures_raw: list[dict], gws: range) -> pd.DataFrame:
    """The PPts frame over `gws`: every player x every (gw, slot) of his current club."""
    short = {t["id"]: t["short_name"] for t in boot["teams"]}
    teams = pd.DataFrame(boot["teams"])[["id", "short_name"]]
    fx = pd.DataFrame(fixtures_raw)[["event", "team_h", "team_a"]].apply(pd.to_numeric, errors="coerce")
    grid = opponent_grid(build_fixture_slots(fx, teams), gws).rename(columns={"team": "TEAM", "vs": "VS"})
    grid["TEAM"] = grid["TEAM"].str.upper()
    base = player_meta(boot).merge(grid, on="TEAM", how="inner")

    r = proj.rows[proj.rows["gw"].isin(list(gws))].copy()
    slot_of = fixture_slots(fixtures_raw)
    r["slot"] = [slot_of.get((int(f), int(t)), 1) for f, t in zip(r["fixture"], r["tm"])]
    r["Start %"] = r["p_start"] * r["avail"]
    p = r["Start %"]
    for col, comp in CATEGORY_OF.items():
        r[col] = _safe_div(r[f"c_{comp}"], p)
    r["5"] = 0.0  # reds: not modelled
    r["CS%"] = np.exp(-r["lam_against"])
    r["% 2+ GC"] = 1 - np.exp(-r["lam_against"]) * (1 + r["lam_against"])
    r["IF START TOTAL"] = r["xp_if_start"] * (r["avail"] > 0)
    r["TRUE TOTAL"] = r["xp"]
    r["IF NOT START TOTAL"] = _safe_div(r["xp"] - p * r["IF START TOTAL"], 1 - p).clip(lower=0.0)
    on_pitch = r["mins"] / 90 * r["avail"]
    r["exp_goals"] = r["sh_xg"] * r["lam_for"] * on_pitch
    r["exp_assists"] = r["sh_xa"] * r["lam_for"] * on_pitch
    keep = ["code", "gw", "slot"] + CATEGORY_COLS + ["CS%", "% 2+ GC", "Start %", "IF NOT START TOTAL",
                                                       "exp_goals", "exp_assists", "IF START TOTAL", "TRUE TOTAL"]
    out = base.merge(r[keep].rename(columns={"code": "Code"}), on=["Code", "gw", "slot"], how="left")
    num = [c for c in keep if c not in ("code", "gw", "slot")]
    out[num] = out[num].fillna(0.0)
    out.loc[out["VS"] == NO_FIXTURE, num] = 0.0
    out["POS2"] = out["POS"]
    out["H/A"] = 1.0
    assert set(r["tm"].map(short).str.upper()) <= set(grid["TEAM"]), "projected club missing from the grid"
    return out[PPTS_COLS].sort_values(["Code", "gw", "slot"]).reset_index(drop=True)


def to_model_table(proj: Projection, boot: dict) -> pd.DataFrame:
    """The per-player `Pipeline.model` frame the explainer reads (rates and minutes basis)."""
    P = proj.rates
    meta = player_meta(boot).set_index("Code")
    lam_for = proj.rows.groupby("code")["lam_for"].mean()
    pos_xg90 = (P.groupby("etype")["expected_goals"].transform("sum")
                / P.groupby("etype")["minutes"].transform("sum") * 90)
    pos_xa90 = (P.groupby("etype")["expected_assists"].transform("sum")
                / P.groupby("etype")["minutes"].transform("sum") * 90)
    m = pd.DataFrame(index=P.index)
    m["Code"] = P.index.astype(int)
    m = m.join(meta, how="left")
    m["POS2"] = m["POS"]
    raw = proj.rows.drop_duplicates("code").set_index("code")
    m["PS Starts"] = P.get("starts_season", pd.Series(0.0, index=P.index))
    m["Season Starts"] = m["PS Starts"]
    m["Season Mins"] = P.get("minutes_season", P["minutes"])
    m["xG90 prior"], m["xA90 prior"] = np.nan, np.nan
    m["LF G+A Mins"] = 0.0
    m["xG90 season"] = _safe_div(P["expected_goals"], P["minutes"]) * 90
    m["xA90 season"] = _safe_div(P["expected_assists"], P["minutes"]) * 90
    m["xG90 group"], m["xA90 group"] = pos_xg90, pos_xa90
    m["xG90 used"] = P["sh_xg"] * lam_for.reindex(P.index)
    m["xA90 used"] = P["sh_xa"] * lam_for.reindex(P.index)
    m["p_start"] = raw["p_start"].reindex(P.index)
    m.attrs["starts_label"] = "this season"
    return m.reset_index(drop=True)


def components_frame(proj: Projection) -> pd.DataFrame:
    """Per (code, gw) component sums after availability: the report's breakdown table."""
    cols = [f"c_{c}" for c in COMPONENTS]
    return proj.rows.groupby(["code", "gw"])[cols + ["xp", "p_start", "avail"]].agg(
        {**{c: "sum" for c in cols}, "xp": "sum", "p_start": "mean", "avail": "mean"})
