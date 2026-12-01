"""Availability per fixture, from the API's status flag, chance and news text.

- suspended, or news with a date ("back 13 Dec", "until 2 Jan"): 0 for
  fixtures that kick off before the date, 1 from it on
- doubtful at c%: c in the first projected GW, (1+c)/2 in the second, then 1
- injured/suspended at 0% with no date: 0, 0.25, 0.5, 0.75, then 1
- left the club ("u"): 0
"""

from __future__ import annotations

import re

import pandas as pd

MONTHS = {m: i for i, m in enumerate(
    ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"], 1)}
NO_DATE_RAMP = (0.0, 0.25, 0.5, 0.75)
_DATE = re.compile(r"(?:until|back|return)\D{0,12}(\d{1,2}) (\w{3})")


def return_date(news: str | None, asof: pd.Timestamp) -> pd.Timestamp | None:
    """The date in 'Expected back 13 Dec' / 'Suspended until 2 Jan', in the year
    that puts it on or after `asof` (allowing a month of slack for stale news)."""
    m = _DATE.search(news or "")
    if not m or m.group(2)[:3].title() not in MONTHS:
        return None
    month, day = MONTHS[m.group(2)[:3].title()], int(m.group(1))
    try:
        d = pd.Timestamp(year=asof.year, month=month, day=day, tz="UTC")
    except ValueError:
        return None
    if d < asof - pd.Timedelta(days=31):
        d = d.replace(year=asof.year + 1)
    return d


def availability(players: pd.DataFrame, fx: pd.DataFrame, first_gw: int, asof: pd.Timestamp) -> pd.Series:
    """P(available) for every (code, fixture) row of `fx`.

    `players`: indexed by code with status, chance (fraction, NaN = fit), news.
    `fx`: rows with code, fixture, gw, kickoff (UTC timestamps).
    """
    out = pd.Series(1.0, index=fx.index)
    meta = players.reindex(fx["code"].values)
    status = meta["status"].fillna("a").values
    chance = meta["chance"].fillna(1.0).values
    news = meta["news"].fillna("").values
    i_gw = (fx["gw"] - first_gw).values
    kick = fx["kickoff"].tolist()  # tz-aware Timestamps (.values would drop the zone)
    cache: dict[str, pd.Timestamp | None] = {}
    for j in range(len(fx)):
        st, c = status[j], chance[j]
        if st == "a" and c >= 1:
            continue
        if st == "u":
            out.iat[j] = 0.0
            continue
        if news[j] not in cache:
            cache[news[j]] = return_date(news[j], asof)
        back = cache[news[j]]
        if back is not None:
            out.iat[j] = float(pd.notna(kick[j]) and kick[j] >= back)
        elif st in ("i", "s", "n") and c == 0:
            k = i_gw[j]
            out.iat[j] = NO_DATE_RAMP[k] if 0 <= k < len(NO_DATE_RAMP) else 1.0
        else:
            k = i_gw[j]
            out.iat[j] = c if k <= 0 else (1 + c) / 2 if k == 1 else 1.0
    return out
