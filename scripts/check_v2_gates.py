"""Re-run the PR1 acceptance checks for the v2 model on the local dataset.

1. Port fidelity: v2 with calibration and odds off, scored exactly as the
   GW13 notebook scored its model (walk-forward, held out GW10-12,
   "relevant" pool = projected >= 1.5 or played). Must match the notebook:
   rank 0.31 +/- 0.005, top-10 4.63 +/- 0.02 (it printed 2 decimals).
2. Odds: walk-forward team-level Poisson deviance against realised team xG,
   GLM alone vs the blend (weight fitted on earlier weeks only).
3. Extremes: team λ by quintile of the GLM's prediction, against actual xG.

Usage:  uv run python scripts/check_v2_gates.py [--season 2026-27] [--snapshot 2026-11-30]
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from fpl_model import api
from fpl_model.sources import footballdata, season
from fpl_model.v2.odds import blend, fit_blend, poisson_deviance
from fpl_model.v2.params import V2Params
from fpl_model.v2.project import project
from fpl_model.v2.team_model import walk_forward

NOTEBOOK = {"rank": 0.31, "top10": 4.63}


def metrics(d: pd.DataFrame, col: str) -> dict[str, float]:
    groups = [x for _, x in d.groupby(["gameweek", "POS"])]
    return {"MAE": (d[col] - d["points"]).abs().mean(), "bias": (d[col] - d["points"]).mean(),
            "rank": np.nanmean([x[col].rank().corr(x["points"].rank()) for x in groups if len(x) > 3]),
            "top10": np.mean([x.nlargest(10, col)["points"].mean() for x in groups if len(x) >= 10])}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--season", default="2026-27")
    ap.add_argument("--snapshot", default=None, help="bootstrap to take positions from (default: newest)")
    args = ap.parse_args()
    snaps = sorted(p for p in api.SNAPSHOT_DIR.iterdir() if (p / "bootstrap.json").exists())
    snap = next(p for p in snaps if p.name == args.snapshot) if args.snapshot else snaps[-1]
    boot = json.loads((snap / "bootstrap.json").read_text())
    d = season.dataset_dir(args.season)
    pgw, fx = pd.read_parquet(d / "player_gameweeks.parquet"), pd.read_parquet(d / "fixtures.parquet")
    hist = season.load_player_matches(args.season, boot, pgw, fx)
    pos = {1: "GK", 2: "DEF", 3: "MID", 4: "FWD"}

    # 1. port fidelity
    bare = V2Params(calibrate=False, use_odds=False)
    actual = hist.groupby(["code", "gameweek"]).agg(points=("total_points", "sum"), minutes=("minutes", "sum"),
                                                    etype=("etype", "first")).reset_index()
    out = []
    for g in range(10, 13):
        pr = project(hist[hist["gameweek"] < g], fx[fx["gameweek"] == g], params=bare)
        p = pr.rows.groupby("code")["xp"].sum().rename("xp")
        a = actual[actual["gameweek"] == g].join(p, on="code").fillna({"xp": 0.0})
        out.append(a)
    d1 = pd.concat(out)
    d1["POS"] = d1["etype"].map(pos)
    d1 = d1[(d1["xp"] >= 1.5) | (d1["minutes"] > 0)]
    m = metrics(d1, "xp")
    ok1 = abs(m["rank"] - NOTEBOOK["rank"]) <= 0.005 and abs(m["top10"] - NOTEBOOK["top10"]) <= 0.02
    print("1. port fidelity, held-out GW10-12:", {k: round(v, 3) for k, v in m.items()},
          "| notebook:", NOTEBOOK, "->", "PASS" if ok1 else "FAIL")

    # 2. odds blend, walk-forward
    teams = sorted(fx["team_h"].unique())
    pairs = walk_forward(hist, 4.0, 2.0, teams, 4)
    short_to_id = {t["short_name"]: t["id"] for t in boot["teams"]}
    odds = footballdata.fetch_season(args.season)
    lam = footballdata.lambdas_by_fixture(footballdata.attach(
        odds, fx.assign(kickoff=pd.to_datetime(fx["kickoff_time"], utc=True)), short_to_id))
    mk = pd.concat([lam[["fixture", "lam_h"]].rename(columns={"lam_h": "lam_mkt"}).assign(home=1),
                    lam[["fixture", "lam_a"]].rename(columns={"lam_a": "lam_mkt"}).assign(home=0)])
    pairs = pairs.assign(home=pairs["was_home"].astype(int)).merge(mk, on=["fixture", "home"], how="left")
    scored = []
    for g in sorted(pairs["gameweek"].unique()):
        tr, te = pairs[pairs["gameweek"] < g], pairs[pairs["gameweek"] == g].copy()
        w, alpha, _ = fit_blend(tr["lam"], tr["lam_mkt"], tr["xg"])
        te["blend"], te["w"] = blend(te["lam"], te["lam_mkt"], w, alpha), w
        scored.append(te)
    s = pd.concat(scored)
    s = s[s["w"] > 0]  # weeks where the blend had enough earlier rows to be fitted
    dev_glm, dev_bl, dev_mk = (poisson_deviance(s["xg"], s[c]) for c in ("lam", "blend", "lam_mkt"))
    print(f"2. team λ deviance vs realised xG, GW{s['gameweek'].min()}-{s['gameweek'].max()} "
          f"({len(s)} team-matches): GLM {dev_glm:.4f} | blend {dev_bl:.4f} | market alone {dev_mk:.4f} "
          f"| weights by week {s.groupby('gameweek')['w'].first().to_dict()} -> {'PASS' if dev_bl <= dev_glm else 'FAIL'}")

    # 3. extremes
    s["quintile"] = pd.qcut(s["lam"], 5, labels=False)
    q = s.groupby("quintile")[["lam", "blend", "lam_mkt", "xg"]].mean()
    print("3. team λ by quintile of the GLM prediction (walk-forward):")
    print(q.round(2).to_string())
    worst = (q[["lam", "blend"]].sub(q["xg"], axis=0)).abs().iloc[[0, -1]]
    print(f"   extreme-quintile error: GLM {worst['lam'].max():.2f}, blend {worst['blend'].max():.2f} (gate 0.10)")


if __name__ == "__main__":
    main()
