"""A small synthetic season for the v2 tests: no network, no local data.

20 clubs with known attack/defence, six played gameweeks of history and two
upcoming. It deliberately includes the awkward cases:
- a double gameweek: GW7 club 1 plays twice
- a blank: GW8 clubs 19 and 20 have no fixture
- a club mover: code 3001 played for club 3 in GW1-3, now club 4
- a new signing with no rows: code 9999 at club 5
- an injured player whose news names a return date between GW7 and GW8
Element ids are code + 7, so any id/code mix-up shows.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

N_TEAMS, HIST_GWS, NEXT_GW = 20, 6, 7
SHAPE = [1] * 2 + [2] * 5 + [3] * 5 + [4] * 3          # element_type of the 15 per club
STARTERS = {0, 2, 3, 4, 5, 7, 8, 9, 10, 12, 13}          # indexes of the usual XI (1 GK, 4 DEF, 4 MID, 2 FWD)
SHARE = {1: 0.0, 2: 0.03, 3: 0.09, 4: 0.2}
KICK0 = pd.Timestamp("2026-08-15 14:00", tz="UTC")


def kickoff(gw: int, k: int = 0) -> pd.Timestamp:
    return KICK0 + pd.Timedelta(days=7 * (gw - 1)) + pd.Timedelta(hours=2 * k)


def _round(gw: int, rng) -> list[tuple[int, int]]:
    teams = rng.permutation(np.arange(1, N_TEAMS + 1))
    return [(int(teams[i]), int(teams[i + 1])) for i in range(0, N_TEAMS, 2)]


@pytest.fixture(scope="session")
def world():
    rng = np.random.default_rng(7)
    att = {t: a for t, a in zip(range(1, N_TEAMS + 1), np.linspace(0.4, -0.4, N_TEAMS))}
    dfn = {t: d for t, d in zip(range(1, N_TEAMS + 1), np.linspace(0.3, -0.3, N_TEAMS))}
    fixtures, fid = [], 1
    for gw in range(1, NEXT_GW + 2):
        pairs = _round(gw, rng)
        if gw == NEXT_GW + 1:  # GW8: clubs 19 and 20 blank
            pairs = [p for p in pairs if 19 not in p and 20 not in p]
        for k, (h, a) in enumerate(pairs):
            fixtures.append({"id": fid, "event": gw, "team_h": h, "team_a": a, "kickoff_time": kickoff(gw, k).isoformat(),
                             "finished": gw <= HIST_GWS})
            fid += 1
        if gw == NEXT_GW:  # GW7: club 1 plays a second match
            other = next(t for t in range(2, N_TEAMS + 1) if t not in pairs[0])
            fixtures.append({"id": fid, "event": gw, "team_h": other, "team_a": 1,
                             "kickoff_time": kickoff(gw, 20).isoformat(), "finished": False})
            fid += 1
    fx = pd.DataFrame(fixtures)

    players = []
    for t in range(1, N_TEAMS + 1):
        for i, et in enumerate(SHAPE):
            players.append({"code": t * 1000 + i + 1, "team": t, "etype": et, "slot": i})
    P = pd.DataFrame(players)
    P.loc[P["code"] == 3001, "team"] = 4                     # the mover is at club 4 now
    P = pd.concat([P, pd.DataFrame([{"code": 9999, "team": 5, "etype": 3, "slot": 99}])], ignore_index=True)
    P["status"], P["chance"], P["news"] = "a", np.nan, ""
    injured = 6013
    P.loc[P["code"] == injured, ["status", "chance"]] = ["i", 0.0]
    back = kickoff(NEXT_GW + 1) - pd.Timedelta(days=2)
    P.loc[P["code"] == injured, "news"] = f"Hamstring injury - Expected back {back.day} {back.strftime('%b')}"

    rows = []
    for f in fx[fx["finished"]].itertuples():
        for side, (tm, opp) in enumerate([(f.team_h, f.team_a), (f.team_a, f.team_h)]):
            lam = np.exp(0.3 + 0.2 * (side == 0) + att[tm] - dfn[opp])
            squad = P[(P["slot"] < 99) & ((P["team"] == tm) & (P["code"] != 3001) | ((P["code"] == 3001) & (tm == (3 if f.event <= 3 else 4))))]
            for p in squad.itertuples():
                start = (p.slot % 15) in STARTERS and rng.random() < 0.9
                mins = int(rng.integers(60, 91)) if start else (int(rng.integers(5, 30)) if rng.random() < 0.3 else 0)
                xg = SHARE[p.etype] * lam * mins / 90 * rng.uniform(0.5, 1.5)
                rows.append({"element": p.code + 7, "code": p.code, "gameweek": f.event, "fixture": f.id,
                             "kickoff_time": f.kickoff_time, "tm": tm, "opp": opp, "was_home": side == 0,
                             "etype": p.etype, "minutes": mins, "starts": int(start), "expected_goals": xg,
                             "expected_assists": xg * 0.7, "total_points": 2 * (mins > 0) + int(rng.random() < xg) * 4,
                             "bonus": int(rng.random() < 0.1), "saves": int(rng.integers(0, 5)) if p.etype == 1 and mins else 0,
                             "yellow_cards": int(rng.random() < 0.05), "defensive_contribution": int(rng.integers(0, 15)) if mins else 0})
    hist = pd.DataFrame(rows).sort_values(["code", "kickoff_time"]).reset_index(drop=True)
    players_frame = P.set_index("code")[["team", "etype", "status", "chance", "news"]]
    boot = {
        "teams": [{"id": t, "short_name": f"T{t:02d}", "name": f"Team {t}"} for t in range(1, N_TEAMS + 1)],
        "elements": [{"id": int(c) + 7, "code": int(c), "web_name": f"P{c}", "team": int(r.team),
                      "element_type": int(r.etype), "status": r.status, "now_cost": 50 + (int(c) % 7) * 5,
                      "chance_of_playing_next_round": None if pd.isna(r.chance) else int(r.chance * 100),
                      "news": r.news, "selected_by_percent": f"{(int(c) % 13) * 1.5:.1f}"}
                     for c, r in players_frame.iterrows()],
        "events": [{"id": g, "is_next": g == NEXT_GW, "finished": g < NEXT_GW,
                    "deadline_time": kickoff(g).isoformat()} for g in range(1, 39)],
    }
    return {"hist": hist, "fixtures": fx, "players": players_frame, "boot": boot, "att": att, "dfn": dfn,
            "fixtures_raw": fx.to_dict("records"), "injured": injured, "asof": kickoff(NEXT_GW) - pd.Timedelta(days=1)}
