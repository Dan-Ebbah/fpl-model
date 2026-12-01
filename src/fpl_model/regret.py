"""Decision regret: how many points a model's line-up calls cost, measured on real squads.

For each archived elite squad at gameweek g, the model picks the XI, captain
and vice from its projections (exactly as `fpl advise` would). That pick is
scored on what happened, with FPL's automatic substitutions and the vice
stepping in for a captain who didn't play. Regret is the gap to the best XI
and captain in hindsight. Lower is better, and unlike MAE it is denominated
in the thing that matters: points left on the table by the decision.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from .decide.lineup import auto_subs, bench_order, best_xi
from .paths import ARCHIVE_DIR
from .rules import ELEMENT_TYPE_POS


def load_squads(gw: int, boot: dict, season: str = "2026-27", archive: Path | None = None,
                limit: int | None = None) -> list[list[int]]:
    """The archived elite managers' 15s at `gw`, as player codes (via `boot`'s id -> code)."""
    root = (archive or ARCHIVE_DIR) / season / "entries"
    code_of = {e["id"]: e["code"] for e in boot["elements"]}
    out = []
    for f in sorted(root.glob(f"*/picks_gw{gw}.json"))[:limit]:
        picks = json.loads(f.read_text()).get("picks", [])
        codes = [code_of.get(p["element"]) for p in picks]
        if len(codes) == 15 and None not in codes:
            out.append(codes)
    return out


def squad_regret(squad: list[int], xp: dict[int, float], pts: dict[int, float], played: dict[int, bool],
                 pos: dict[int, str]) -> dict[str, float]:
    """One squad, one gameweek: realised points of the model's call vs the hindsight best."""
    v = {c: xp.get(c, 0.0) for c in squad}
    a = {c: pts.get(c, 0.0) for c in squad}
    xi, cap, _, _ = best_xi(squad, v, pos)
    vice = max((c for c in xi if c != cap), key=lambda c: v[c])
    team = auto_subs(xi, bench_order(squad, xi, v, pos), played, pos)
    armband = cap if played.get(cap, False) else (vice if played.get(vice, False) and vice in team else None)
    realised = sum(a[c] for c in team) + (a[armband] if armband is not None else 0.0)
    _, best_cap, hindsight, _ = best_xi(squad, a, pos)
    return {"realised": realised, "hindsight": hindsight, "xi_regret": hindsight - realised,
            "cap_regret": a[best_cap] - (a[armband] if armband is not None else 0.0)}


def gw_regret(rows: pd.DataFrame, squads: list[list[int]]) -> pd.DataFrame:
    """Regret for every squad, from one variant's rows for one gameweek.

    `rows`: Code, POS, xp, points, minutes (players missing from rows count
    as 0 xP / did not play).
    """
    xp = rows.set_index("Code")["xp"].to_dict()
    pts = rows.set_index("Code")["points"].to_dict()
    played = (rows.set_index("Code")["minutes"] > 0).to_dict()
    pos = rows.set_index("Code")["POS"].to_dict()
    out = []
    for i, sq in enumerate(squads):
        if any(c not in pos for c in sq):
            continue
        out.append({"squad": i, **squad_regret(sq, xp, pts, played, pos)})
    return pd.DataFrame(out)


def regret_table(table: pd.DataFrame, boots: dict[int, dict], limit: int | None = None) -> pd.DataFrame:
    """(variant, gw, squad) regret for every gameweek that has archived squads.

    `table` is the backtest's long table; `boots` maps gw -> the bootstrap
    used for that replay (for the id -> code mapping of the archive picks).
    """
    out = []
    for gw, boot in boots.items():
        squads = load_squads(gw, boot, limit=limit)
        if not squads:
            continue
        pos_all = {e["code"]: ELEMENT_TYPE_POS[e["element_type"]] for e in boot["elements"]}
        week = table[table["gw"] == gw]
        # outcomes are the same whichever variant a row came from; a player one variant
        # didn't project still played (or didn't) and needs a position
        acts = week.groupby("Code")[["points", "minutes"]].max()
        codes = sorted({c for sq in squads for c in sq} | set(acts.index))
        base = pd.DataFrame({"Code": codes, "POS": [pos_all.get(c) for c in codes]})
        base = base.join(acts, on="Code").fillna({"points": 0.0, "minutes": 0.0})
        for variant, rows in week.groupby("variant"):
            r = base.merge(rows[["Code", "xp"]], on="Code", how="left").fillna({"xp": 0.0})
            out.append(gw_regret(r[r["POS"].notna()], squads).assign(variant=variant, gw=gw))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()
