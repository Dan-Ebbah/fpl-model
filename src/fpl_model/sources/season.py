"""The current season's per-match dataset, from the FPL API.

`refresh` writes data/dataset/<season>/ (CSV + parquet):

  players           one row per player: season-to-date totals, price,
                    ownership, xG/xA, status/news (bootstrap "elements")
  player_gameweeks  one row per player x fixture he was registered for:
                    minutes, points, goals, xG, xA, bps, bonus, saves ...
                    (element-summary "history" for every player)
  teams             one row per club: FPL strength ratings
  fixtures          all 380 fixtures with scores and difficulty ratings
  team_matches      one row per team x match (long form), with xG, bonus,
                    saves ... summed from the player rows
  team_season       league table plus season aggregates

`load_player_matches` turns player_gameweeks into the model's canonical
frame: keyed by `code`, with the club and opponent at the time of the match.
"""

from __future__ import annotations

import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

from .. import api, paths

DATASET_DIR = paths.DATA_DIR / "dataset"
POSITIONS = {1: "GKP", 2: "DEF", 3: "MID", 4: "FWD"}

# per-player GW stats worth summing to team level
TEAM_SUM_COLS = [
    "expected_goals", "expected_assists",
    "bonus", "bps", "total_points", "saves", "yellow_cards", "red_cards",
    "defensive_contribution", "clearances_blocks_interceptions",
    "recoveries", "tackles", "influence", "creativity", "threat",
]

# what the model reads from a player-match row (see load_player_matches)
MATCH_COLS = [
    "code", "element", "gameweek", "fixture", "kickoff_time", "tm", "opp", "was_home", "etype",
    "minutes", "starts", "total_points", "expected_goals", "expected_assists", "bonus", "saves",
    "yellow_cards", "defensive_contribution",
]


def season_label(boot: dict) -> str:
    """'2026-27' from the bootstrap's first deadline (the payload has no season field)."""
    first = pd.Timestamp(boot["events"][0]["deadline_time"])
    y = first.year if first.month >= 7 else first.year - 1
    return f"{y}-{str(y + 1)[-2:]}"


def dataset_dir(season: str) -> Path:
    return DATASET_DIR / season


# --- builders ----------------------------------------------------------------

def build_players(boot: dict) -> pd.DataFrame:
    teams = {t["id"]: t["name"] for t in boot["teams"]}
    df = pd.DataFrame(boot["elements"])
    df.insert(1, "team_name", df["team"].map(teams))
    df.insert(2, "position", df["element_type"].map(POSITIONS))
    df["price"] = df["now_cost"] / 10
    for c in df.columns:  # these come back as strings from the API
        if c.startswith(("expected_", "ep_", "form", "points_per", "value_",
                         "selected_by", "influence", "creativity", "threat", "ict")):
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def fetch_all_histories(player_ids: list[int], workers: int = 8) -> pd.DataFrame:
    rows: list[dict] = []
    failed: list[int] = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = {pool.submit(api.fetch_player_history, pid): pid for pid in player_ids}
        for i, fut in enumerate(as_completed(futs), 1):
            pid = futs[fut]
            try:
                rows.extend(fut.result()["history"])
            except Exception as e:  # noqa: BLE001 - one bad player must not sink the pull
                failed.append(pid)
                print(f"  ! player {pid}: {e}", file=sys.stderr)
            if i % 200 == 0:
                print(f"  {i}/{len(player_ids)} players fetched")
    if failed:
        raise RuntimeError(f"{len(failed)} player histories failed to download: {failed[:10]} ...")
    df = pd.DataFrame(rows)
    for c in df.columns:
        if c.startswith(("expected_", "influence", "creativity", "threat", "ict")):
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def build_player_gameweeks(hist: pd.DataFrame, players: pd.DataFrame, boot: dict) -> pd.DataFrame:
    teams = {t["id"]: t["name"] for t in boot["teams"]}
    meta = players[["id", "web_name", "team", "team_name", "position"]].rename(columns={"id": "element"})
    df = hist.merge(meta, on="element", how="left")
    df["opponent_name"] = df["opponent_team"].map(teams)
    df["price"] = df["value"] / 10
    df = df.rename(columns={"round": "gameweek"})
    front = ["element", "web_name", "team", "team_name", "position", "gameweek",
             "fixture", "opponent_team", "opponent_name", "was_home", "kickoff_time"]
    return df[front + [c for c in df.columns if c not in front]].sort_values(
        ["gameweek", "kickoff_time", "element"]).reset_index(drop=True)


def build_fixtures(fixtures: list[dict], boot: dict) -> pd.DataFrame:
    teams = {t["id"]: t["name"] for t in boot["teams"]}
    df = pd.DataFrame(fixtures)
    df["team_h_name"] = df["team_h"].map(teams)
    df["team_a_name"] = df["team_a"].map(teams)
    df = df.rename(columns={"event": "gameweek"})
    if "stats" in df:  # nested per-fixture stats; kept as JSON text
        df["stats"] = df["stats"].map(json.dumps)
    return df.sort_values(["gameweek", "kickoff_time"]).reset_index(drop=True)


def build_team_matches(fx: pd.DataFrame, pgw: pd.DataFrame) -> pd.DataFrame:
    played = fx[fx["finished"]].copy()
    home = played.assign(team=played["team_h"], team_name=played["team_h_name"],
                         opponent=played["team_a"], opponent_name=played["team_a_name"],
                         was_home=True, goals_for=played["team_h_score"],
                         goals_against=played["team_a_score"], difficulty=played["team_h_difficulty"])
    away = played.assign(team=played["team_a"], team_name=played["team_a_name"],
                         opponent=played["team_h"], opponent_name=played["team_h_name"],
                         was_home=False, goals_for=played["team_a_score"],
                         goals_against=played["team_h_score"], difficulty=played["team_a_difficulty"])
    cols = ["id", "gameweek", "kickoff_time", "team", "team_name", "opponent",
            "opponent_name", "was_home", "goals_for", "goals_against", "difficulty"]
    tm = pd.concat([home[cols], away[cols]]).rename(columns={"id": "fixture"})
    tm["result"] = np.select([tm["goals_for"] > tm["goals_against"], tm["goals_for"] < tm["goals_against"]],
                             ["W", "L"], "D")
    tm["points"] = tm["result"].map({"W": 3, "D": 1, "L": 0})
    tm["clean_sheet"] = (tm["goals_against"] == 0).astype(int)
    # the club at match time is the fixture side the player was on, not his current club
    side = np.where(pgw["was_home"], pgw["fixture"].map(fx.set_index("id")["team_h"]),
                    pgw["fixture"].map(fx.set_index("id")["team_a"]))
    p = pgw.assign(team=side)
    sum_cols = [c for c in TEAM_SUM_COLS if c in p.columns]
    grp = p.groupby(["fixture", "team"])
    agg = grp[sum_cols].sum().add_prefix("squad_")
    # every full-match player carries the whole team xGC, so the team figure is the max
    agg["squad_expected_goals_conceded"] = grp["expected_goals_conceded"].max()
    tm = tm.merge(agg.reset_index(), on=["fixture", "team"], how="left")
    return tm.sort_values(["gameweek", "kickoff_time", "team"]).reset_index(drop=True)


def build_team_season(tm: pd.DataFrame, teams: pd.DataFrame) -> pd.DataFrame:
    g = tm.groupby(["team", "team_name"])
    out = g.agg(played=("fixture", "count"), won=("result", lambda s: (s == "W").sum()),
                drawn=("result", lambda s: (s == "D").sum()), lost=("result", lambda s: (s == "L").sum()),
                goals_for=("goals_for", "sum"), goals_against=("goals_against", "sum"),
                points=("points", "sum"), clean_sheets=("clean_sheet", "sum"))
    for c in tm.columns:
        if c.startswith("squad_"):
            out[c] = g[c].sum()
    out = out.reset_index()
    out["goal_difference"] = out["goals_for"] - out["goals_against"]
    strength = teams[["id", "short_name", "strength", "strength_overall_home", "strength_overall_away",
                      "strength_attack_home", "strength_attack_away", "strength_defence_home",
                      "strength_defence_away"]].rename(columns={"id": "team"})
    out = out.merge(strength, on="team", how="left")
    out = out.sort_values(["points", "goal_difference", "goals_for"], ascending=False).reset_index(drop=True)
    out.insert(0, "rank", range(1, len(out) + 1))
    return out


def _write(df: pd.DataFrame, dest: Path, name: str) -> None:
    df.to_csv(dest / f"{name}.csv", index=False)
    df.to_parquet(dest / f"{name}.parquet", index=False)
    print(f"  {name:<18} {len(df):>6} rows x {df.shape[1]} cols")


def refresh(boot: dict | None = None, fixtures_raw: list[dict] | None = None,
            dest: Path | None = None, workers: int = 8) -> Path:
    """Re-download the whole season dataset (about 800 player histories, 1-2 minutes).

    Every player is refetched, not only those who played: a squad player's
    0-minute rows are what the minutes model learns benchings from.
    """
    boot = boot or api.fetch_bootstrap()
    fixtures_raw = fixtures_raw or api.fetch_fixtures()
    season = season_label(boot)
    dest = dest or dataset_dir(season)
    dest.mkdir(parents=True, exist_ok=True)
    print(f"season {season} dataset -> {dest}")
    players = build_players(boot)
    teams = pd.DataFrame(boot["teams"])
    fx = build_fixtures(fixtures_raw, boot)
    print(f"fetching per-gameweek history for {len(players)} players")
    hist = fetch_all_histories(players["id"].tolist(), workers)
    pgw = build_player_gameweeks(hist, players, boot)
    tm = build_team_matches(fx, pgw)
    for df, name in [(players, "players"), (pgw, "player_gameweeks"), (teams, "teams"), (fx, "fixtures"),
                     (tm, "team_matches"), (build_team_season(tm, teams), "team_season")]:
        _write(df, dest, name)
    cur = next((e["id"] for e in boot["events"] if e["is_current"]), None)
    (dest / "README.md").write_text(
        f"# Premier League {season} dataset\n\nSource: official FPL API, pulled {pd.Timestamp.now():%Y-%m-%d %H:%M}. "
        f"Current gameweek: {cur}. Fixtures finished: {int(fx['finished'].sum())}/{len(fx)}.\n\n"
        "Rebuild: `uv run python scripts/build_dataset.py`\n\n" + (__doc__ or "")
    )
    return dest


def latest_gameweek(season: str) -> int | None:
    """Newest gameweek present in the stored player_gameweeks, or None if there is no dataset."""
    f = dataset_dir(season) / "player_gameweeks.parquet"
    if not f.exists():
        return None
    return int(pd.read_parquet(f, columns=["gameweek"])["gameweek"].max())


# --- canonical frame -----------------------------------------------------------

def load_player_matches(season: str, boot: dict, pgw: pd.DataFrame | None = None,
                        fixtures: pd.DataFrame | None = None) -> pd.DataFrame:
    """One row per player x fixture, keyed by `code`, oldest first per player.

    `tm` / `opp` are the clubs at the time of the match (a player who moved
    keeps his old club on his old rows). `etype` comes from `boot`, the
    bootstrap the caller is projecting from: a replay passes its snapshot's.
    """
    d = dataset_dir(season)
    pgw = pgw if pgw is not None else pd.read_parquet(d / "player_gameweeks.parquet")
    fixtures = fixtures if fixtures is not None else pd.read_parquet(d / "fixtures.parquet")
    els = pd.DataFrame(boot["elements"])
    code_of = dict(zip(els["id"], els["code"]))
    etype_of = dict(zip(els["id"], els["element_type"]))
    out = pgw.join(fixtures.set_index("id")[["team_h", "team_a"]], on="fixture")
    out["tm"] = np.where(out["was_home"], out["team_h"], out["team_a"])
    out["opp"] = np.where(out["was_home"], out["team_a"], out["team_h"])
    out["code"] = out["element"].map(code_of)
    out["etype"] = out["element"].map(etype_of)
    missing = out["code"].isna()
    if missing.any():  # a player the bootstrap has never heard of: drop rather than invent an id
        print(f"  ({int(missing.sum())} player-match rows have no code in this bootstrap; dropped)")
        out = out[~missing]
    out["code"] = out["code"].astype(int)
    out["etype"] = out["etype"].astype(int)
    for c in MATCH_COLS:
        if c not in out:
            out[c] = 0
    out = out[MATCH_COLS].sort_values(["code", "kickoff_time"]).reset_index(drop=True)
    assert not out.duplicated(["code", "fixture"]).any(), "duplicate player-fixture rows"
    return out
