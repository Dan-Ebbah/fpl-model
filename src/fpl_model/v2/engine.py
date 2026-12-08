"""Build a `Pipeline` from the v2 model: the entry point `pipeline.build_pipeline` delegates to.

refresh=True   live bootstrap + fixtures (stored as today's snapshot), the
               season dataset re-downloaded if it is behind, today's odds
refresh=False  offline: the newest stored snapshot, the stored dataset and
               the newest cached odds; no network
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass

import pandas as pd

from .. import api
from ..contract import Pipeline
from ..sources import footballdata, season
from .adapter import to_model_table, to_ppts
from .availability import flagged_out, mark_unavailable
from .params import DEFAULT_PARAMS, V2Params
from .project import Projection, project
from .team_model import team_form_table


@dataclass
class Inputs:
    boot: dict
    fixtures_raw: list[dict]
    asof: pd.Timestamp
    season: str
    next_gw: int
    hist: pd.DataFrame
    players: pd.DataFrame
    market: pd.DataFrame | None
    notes: list[str]


def latest_snapshot() -> tuple[dict, list[dict], pd.Timestamp]:
    dirs = sorted(p for p in api.SNAPSHOT_DIR.iterdir()
                  if p.is_dir() and (p / "bootstrap.json").exists() and (p / "fixtures.parquet").exists())
    if not dirs:
        raise SystemExit("no stored snapshot: run with --refresh (or `python -m fpl_model.api`) first")
    d = dirs[-1]
    fixtures = pd.read_parquet(d / "fixtures.parquet").drop(columns=["stats"], errors="ignore")
    return json.loads((d / "bootstrap.json").read_text()), fixtures.to_dict("records"), pd.Timestamp(d.name, tz="UTC")


def boots_by_gameweek(boots: Iterable[dict], season_label: str, before_gw: int | None = None) -> dict[int, dict]:
    """gameweek -> the last bootstrap taken before its deadline, for one season.

    `boots` oldest first. Bootstraps from other seasons are dropped before
    choosing: flags are keyed by (code, gameweek) alone, so last season's GW5
    must never stand in for a missing GW5 snapshot this season. Feeds
    availability.flagged_out.
    """
    out: dict[int, dict] = {}
    for boot in boots:
        nxt = next((int(e["id"]) for e in boot["events"] if e.get("is_next")), None)
        if nxt is None or (before_gw is not None and nxt >= before_gw):
            continue
        if season.season_label(boot) != season_label:
            continue
        out[nxt] = boot  # oldest first: the latest one before the deadline wins
    return out


def deadline_boots(before_gw: int, season_label: str, snap_dir=None) -> dict[int, dict]:
    """`boots_by_gameweek` over the stored snapshots."""
    root = snap_dir or api.SNAPSHOT_DIR
    if not root.exists():
        return {}
    dirs = sorted(p for p in root.iterdir() if p.is_dir() and (p / "bootstrap.json").exists())
    return boots_by_gameweek((json.loads((d / "bootstrap.json").read_text()) for d in dirs),
                             season_label, before_gw)


def next_gameweek(boot: dict) -> int:
    nxt = next((int(e["id"]) for e in boot["events"] if e.get("is_next")), None)
    if nxt is None:
        raise SystemExit("the bootstrap has no upcoming gameweek (season over?)")
    return nxt


def players_frame(boot: dict) -> pd.DataFrame:
    """code -> current club, element_type, availability inputs, name, price, ownership."""
    els = pd.DataFrame(boot["elements"])
    return pd.DataFrame({
        "team": els["team"].astype(int).values, "etype": els["element_type"].astype(int).values,
        "status": els["status"].values, "chance": (els["chance_of_playing_next_round"] / 100).values,
        "news": els["news"].fillna("").values, "web_name": els["web_name"].values,
        "price": (els["now_cost"] / 10).values,
        "own": pd.to_numeric(els["selected_by_percent"], errors="coerce").fillna(0).values / 100,
    }, index=pd.Index(els["code"].astype(int), name="code"))


def market_lambdas(boot: dict, fixtures_raw: list[dict], season_label: str, refresh: bool,
                   notes: list[str]) -> pd.DataFrame | None:
    """Bookmaker λ for this season's played fixtures (to fit the blend) and the upcoming round."""
    short_to_id = {t["short_name"]: t["id"] for t in boot["teams"]}
    fx = pd.DataFrame(fixtures_raw)
    fx["kickoff"] = pd.to_datetime(fx["kickoff_time"], utc=True)
    frames = []
    try:
        if refresh:
            frames = [footballdata.fetch_season(season_label), footballdata.fetch_upcoming()]
        else:
            frames = [f for f in (footballdata.latest_cached("season", season_label),
                                  footballdata.latest_cached("fixtures")) if f is not None]
    except Exception as e:  # noqa: BLE001 - odds are an input, never a reason to fail the run
        notes.append(f"odds unavailable ({type(e).__name__}: {e}); team strength from the xG model alone")
        return None
    if not frames:
        notes.append("no cached odds; team strength from the xG model alone")
        return None
    odds = pd.concat(frames, ignore_index=True)
    lam = footballdata.lambdas_by_fixture(footballdata.attach(odds, fx, short_to_id))
    return lam


def load_inputs(refresh: bool = False, boot: dict | None = None, fixtures_raw: list[dict] | None = None,
                persist: bool = True, use_odds: bool = True) -> Inputs:
    notes: list[str] = []
    if refresh:
        boot = boot or api.fetch_bootstrap()
        fixtures_raw = fixtures_raw or api.fetch_fixtures()
        if persist:
            api.snapshot(bootstrap=boot, fixtures=fixtures_raw)
        asof = pd.Timestamp.now(tz="UTC")
    elif boot is None or fixtures_raw is None:
        boot, fixtures_raw, asof = latest_snapshot()
    else:
        asof = pd.Timestamp.now(tz="UTC")
    label = season.season_label(boot)
    nxt = next_gameweek(boot)
    finished = max((int(e["id"]) for e in boot["events"] if e.get("finished")), default=0)
    have = season.latest_gameweek(label)
    if have is None or have < finished:
        if refresh:
            print(f"(season dataset is at GW{have}, GW{finished} has finished: re-downloading)")
            season.refresh(boot, fixtures_raw)
        elif have is None:
            raise SystemExit("no season dataset: run `uv run python scripts/build_dataset.py` or use --refresh")
        else:
            notes.append(f"dataset stops at GW{have} but GW{finished} has finished: projections miss recent matches")
    hist = season.load_player_matches(label, boot)
    hist = hist[hist["gameweek"] < nxt]
    boots = deadline_boots(nxt, label)
    hist = mark_unavailable(hist, flagged_out(boots))
    missing = sorted(set(hist["gameweek"].unique()) - set(boots))
    if missing:
        notes.append(f"no deadline snapshot for GW{', GW'.join(map(str, missing))}: "
                     "matches missed injured in those weeks count as non-selection")
    market = market_lambdas(boot, fixtures_raw, label, refresh, notes) if use_odds else None
    return Inputs(boot, fixtures_raw, asof, label, nxt, hist, players_frame(boot), market, notes)


def run_projection(inp: Inputs, params: V2Params = DEFAULT_PARAMS, last_gw: int = 38) -> Projection:
    fx = pd.DataFrame(inp.fixtures_raw)
    up = fx[(fx["event"] >= inp.next_gw) & (fx["event"] <= last_gw)]
    teams = sorted(t["id"] for t in inp.boot["teams"])
    return project(inp.hist, up, inp.players, params, teams=teams, market=inp.market,
                   asof=inp.asof, first_gw=inp.next_gw)


def build(refresh: bool = False, boot: dict | None = None, fixtures_raw: list[dict] | None = None,
          persist: bool = True, gws: range | None = None, params: V2Params = DEFAULT_PARAMS) -> Pipeline:
    """The v2 `Pipeline`: PPts-shaped projections from the next deadline to `gws.stop - 1`."""
    inp = load_inputs(refresh, boot, fixtures_raw, persist, use_odds=params.use_odds)
    last = (gws.stop - 1) if gws is not None else 38
    proj = run_projection(inp, params, last_gw=last)
    window = range(inp.next_gw, last + 1)
    short = {t["id"]: t["short_name"] for t in inp.boot["teams"]}
    for n in inp.notes:
        print(f"(v2: {n})")
    return Pipeline(
        ppts=to_ppts(proj, inp.boot, inp.fixtures_raw, window),
        model=to_model_table(proj, inp.boot),
        team_form=team_form_table(proj.ratings, inp.hist, short),
        style=None,
        boot=inp.boot,
        projection=proj,
        inputs=inp,
    )
