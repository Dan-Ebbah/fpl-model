"""Bookmaker odds from football-data.co.uk (free CSVs, no key).

- season file  mmz4281/<yyzz>/E0.csv: every played Premier League match with
  pre-match odds (Avg*, B365*: collected 1-3 days before kick-off) and
  closing odds (*C* columns). Only the pre-match columns are used: closing
  prices know the team sheets, which a deadline decision can't.
- fixtures.csv: the next round or so of upcoming matches, all leagues.

Downloads are cached per day under data/raw/football-data/. Every
fixtures.csv fetched is also kept, because it is the only point-in-time
record of the odds we had at a deadline.
"""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import yaml

from .. import paths

BASE = "https://www.football-data.co.uk"
CACHE_DIR = paths.DATA_DIR / "raw" / "football-data"
NAMES_FILE = Path(__file__).with_name("team_names.yaml")
TIMEOUT = 30


def season_code(season: str) -> str:
    """'2026-27' -> '2627'."""
    start = int(season[:4])
    return f"{start % 100:02d}{(start + 1) % 100:02d}"


def _get(url: str, dest: Path, refresh: bool) -> Path:
    if dest.exists() and not refresh:
        return dest
    r = requests.get(url, timeout=TIMEOUT, headers={"User-Agent": "fpl-model"})
    r.raise_for_status()
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(r.content)
    return dest


def _read(path: Path) -> pd.DataFrame:
    return pd.read_csv(io.StringIO(path.read_text(encoding="utf-8-sig")))


def fetch_season(season: str, date: str | None = None, refresh: bool = False) -> pd.DataFrame:
    """The season's played matches (E0 = Premier League), cached once per `date` (default today)."""
    date = date or pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%d")
    code = season_code(season)
    path = _get(f"{BASE}/mmz4281/{code}/E0.csv", CACHE_DIR / f"E0_{code}_{date}.csv", refresh)
    return _with_kickoff(_read(path))


def fetch_upcoming(date: str | None = None, refresh: bool = False) -> pd.DataFrame:
    """Upcoming Premier League matches with odds, cached once per `date` (default today)."""
    date = date or pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%d")
    path = _get(f"{BASE}/fixtures.csv", CACHE_DIR / f"fixtures_{date}.csv", refresh)
    df = _read(path)
    return _with_kickoff(df[df["Div"] == "E0"].reset_index(drop=True))


def latest_cached(kind: str = "fixtures", season: str | None = None) -> pd.DataFrame | None:
    """The newest cached file of a kind, for offline runs; None if there is none."""
    pattern = "fixtures_*.csv" if kind == "fixtures" else f"E0_{season_code(season)}_*.csv"
    files = sorted(CACHE_DIR.glob(pattern))
    if not files:
        return None
    df = _read(files[-1])
    if kind == "fixtures":
        df = df[df["Div"] == "E0"].reset_index(drop=True)
    return _with_kickoff(df)


def _with_kickoff(df: pd.DataFrame) -> pd.DataFrame:
    """Add a UTC `kickoff` from the UK-local Date (dd/mm/yy[yy]) and Time columns."""
    if df.empty:
        return df.assign(kickoff=pd.Series(dtype="datetime64[ns, UTC]"))
    date = pd.to_datetime(df["Date"], dayfirst=True, format="mixed")
    time = df["Time"].fillna("15:00") if "Time" in df else "15:00"
    local = pd.to_datetime(date.dt.strftime("%Y-%m-%d") + " " + time)
    df = df.copy()
    df["kickoff"] = local.dt.tz_localize("Europe/London", ambiguous="NaT", nonexistent="shift_forward").dt.tz_convert("UTC")
    return df


def load_names() -> dict[str, str]:
    """football-data team name -> FPL short_name."""
    return yaml.safe_load(NAMES_FILE.read_text())


def attach(odds: pd.DataFrame, fixtures: pd.DataFrame, short_to_id: dict[str, int],
           tolerance_days: int = 3) -> pd.DataFrame:
    """Map odds rows to FPL fixture ids by (home, away) and kick-off date.

    `fixtures` has id, team_h, team_a, kickoff (UTC). Raises on a team name
    the map doesn't know, so a promoted club can't silently lose its odds.
    Unmatched rows (e.g. a match the FPL calendar has moved) are dropped.
    """
    if odds.empty:
        return odds.assign(fixture=pd.Series(dtype=int))
    names = load_names()
    unknown = sorted((set(odds["HomeTeam"]) | set(odds["AwayTeam"])) - set(names))
    if unknown:
        raise KeyError(f"football-data team names missing from {NAMES_FILE.name}: {unknown}")
    o = odds.copy()
    o["team_h"] = o["HomeTeam"].map(names).map(short_to_id)
    o["team_a"] = o["AwayTeam"].map(names).map(short_to_id)
    o = o.dropna(subset=["team_h", "team_a"])
    o[["team_h", "team_a"]] = o[["team_h", "team_a"]].astype(int)
    f = fixtures[["id", "team_h", "team_a", "kickoff"]].rename(columns={"id": "fixture", "kickoff": "fpl_kickoff"})
    m = o.merge(f, on=["team_h", "team_a"], how="inner")
    gap = (m["kickoff"] - m["fpl_kickoff"]).abs()
    m = m[gap.isna() | (gap <= pd.Timedelta(days=tolerance_days))]
    return m.drop_duplicates("fixture").reset_index(drop=True)


def lambdas_by_fixture(odds_attached: pd.DataFrame) -> pd.DataFrame:
    """fixture -> market λ for home and away (rows that inverted cleanly only)."""
    from ..v2.odds import market_lambdas

    if odds_attached.empty:
        return pd.DataFrame(columns=["fixture", "lam_h", "lam_a", "resid"])
    lam = market_lambdas(odds_attached)
    out = pd.concat([odds_attached[["fixture"]], lam], axis=1)
    out = out[out["ok"]].drop(columns="ok")
    out["fixture"] = out["fixture"].astype(int)
    return out[np.isfinite(out["lam_h"])].reset_index(drop=True)
