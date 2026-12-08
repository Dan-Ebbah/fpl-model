"""v2 model pieces: scoring maths, team GLM, minutes features, availability, the projection."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from fpl_model.v2.availability import availability, flagged_out, mark_unavailable, return_date
from fpl_model.v2.engine import boots_by_gameweek, deadline_boots
from fpl_model.v2.minutes import MinutesModel, minute_feats, selection_history
from fpl_model.v2.params import V2Params
from fpl_model.v2.project import project
from fpl_model.v2.scoring import e_floor
from fpl_model.v2.team_model import fit_teams, walk_forward

HIST_GWS, NEXT_GW = 6, 7  # as in conftest.py

BARE = V2Params(calibrate=False, use_odds=False)


@pytest.mark.parametrize("lam", [0.05, 0.4, 1.3, 2.7, 4.5])
@pytest.mark.parametrize("d", [2, 3])
def test_e_floor_matches_brute_force(lam, d):
    brute = sum(math.exp(-lam) * lam ** k / math.factorial(k) * (k // d) for k in range(60))
    assert e_floor(lam, d) == pytest.approx(brute, abs=1e-9)


def test_team_glm_recovers_the_ordering(world):
    r = fit_teams(world["hist"], hl=1000, ridge=0.5)
    true_att = pd.Series(world["att"])
    fit_att = pd.Series(r.att).reindex(true_att.index)
    assert np.corrcoef(true_att, fit_att)[0, 1] > 0.8
    assert r.home > 0  # the synthetic home edge is +0.2 on the log scale


def test_ridge_shrinks_ratings_toward_zero(world):
    loose, tight = fit_teams(world["hist"], 1000, ridge=0.1), fit_teams(world["hist"], 1000, ridge=50)
    assert np.abs(list(tight.att.values())).sum() < np.abs(list(loose.att.values())).sum()


def test_walk_forward_only_uses_earlier_weeks(world):
    h = world["hist"]
    a = walk_forward(h, 4.0, 2.0, list(range(1, 21)), from_gw=4)
    future = h.copy()
    future.loc[future["gameweek"] == HIST_GWS, "expected_goals"] *= 10  # change the last week's outcomes
    b = walk_forward(future, 4.0, 2.0, list(range(1, 21)), from_gw=4)
    early = a["gameweek"] < HIST_GWS
    assert np.allclose(a.loc[early, "lam"], b.loc[early, "lam"])  # predictions for earlier weeks unchanged


def _naive_minute_feats(h: pd.DataFrame) -> pd.DataFrame:
    """The notebook's per-player-lambda implementation, kept as the reference."""
    h = h.copy()
    g = h.groupby("code")
    s, m = h["starts"].clip(0, 1).astype(float), (h["minutes"] / 90).astype(float)
    h["f_s1"] = g["starts"].shift(1)
    roll = lambda x, n: x.groupby(h["code"]).transform(lambda v: v.shift(1).rolling(n, min_periods=1).mean())  # noqa: E731
    h["f_s3"], h["f_s6"], h["f_m3"] = roll(s, 3), roll(s, 6), roll(m, 3)
    h["f_sall"] = s.groupby(h["code"]).transform(lambda v: v.shift(1).expanding().mean())
    h["f_n"] = np.log1p(g.cumcount())
    return h


def test_vectorised_minute_features_match_the_reference(world):
    h = world["hist"]
    a, b = minute_feats(h), _naive_minute_feats(h)
    for c in ["f_s1", "f_s3", "f_s6", "f_m3", "f_sall", "f_n"]:
        pd.testing.assert_series_equal(a[c], b[c], check_names=False)


def test_minute_features_never_see_the_row_itself(world):
    h = world["hist"].copy()
    base = minute_feats(h)
    h.loc[h["gameweek"] == HIST_GWS, ["starts", "minutes"]] = [1, 90]  # rewrite the last week
    moved = minute_feats(h)
    keep = h["gameweek"] <= HIST_GWS  # features of every row, last week included, use only earlier rows
    assert np.allclose(base.loc[keep, "f_s3"].fillna(-1), moved.loc[keep, "f_s3"].fillna(-1))


def test_regular_starters_get_high_start_chance(world):
    h = world["hist"]
    pred = MinutesModel.fit(h).next_match(h, pd.Index([1001, 1003, 1002, 9999]))
    assert pred.loc[1001, "p_start"] > 0.7           # first-choice keeper
    assert pred.loc[1002, "p_start"] < 0.3           # backup keeper
    assert pred.loc[9999, "p_start"] < pred.loc[1001, "p_start"]  # unproven signing


@pytest.mark.parametrize("news, asof, expect", [
    ("Expected back 13 Dec", "2026-12-01", "2026-12-13"),
    ("Suspended until 2 Jan", "2026-12-20", "2027-01-02"),       # rolls into next year
    ("Knee injury - Expected back 05 Sep", "2026-09-10", "2026-09-05"),  # stale by days: same year
    ("Knock - 75% chance of playing", "2026-12-01", None),
])
def test_return_date(news, asof, expect):
    got = return_date(news, pd.Timestamp(asof, tz="UTC"))
    assert (got is None and expect is None) or got == pd.Timestamp(expect, tz="UTC")


def test_availability_is_per_fixture(world):
    fx = pd.DataFrame({"code": [world["injured"]] * 2, "fixture": [1, 2], "gw": [NEXT_GW, NEXT_GW + 1],
                       "kickoff": [world["fixtures"].query("event == @NEXT_GW")["kickoff_time"].map(pd.Timestamp).iloc[0],
                                   world["fixtures"].query("event == @NEXT_GW + 1")["kickoff_time"].map(pd.Timestamp).iloc[0]]})
    av = availability(world["players"], fx, NEXT_GW, world["asof"])
    assert list(av) == [0.0, 1.0]


def test_doubtful_ramp_and_unavailable(world):
    p = pd.DataFrame({"status": ["d", "u", "i"], "chance": [0.5, 0.0, 0.0], "news": ["", "", "no date"]},
                     index=[1, 2, 3])
    k = pd.Timestamp("2026-12-05", tz="UTC")
    fx = pd.DataFrame({"code": [1, 1, 1, 2, 3, 3], "fixture": range(6), "gw": [7, 8, 9, 7, 7, 8], "kickoff": [k] * 6})
    assert list(availability(p, fx, 7, k)) == [0.5, 0.75, 1.0, 0.0, 0.0, 0.25]


def test_projection_handles_doubles_blanks_movers_and_signings(world):
    up = world["fixtures"][world["fixtures"]["event"] >= NEXT_GW]
    pr = project(world["hist"], up, world["players"], BARE, teams=list(range(1, 21)), asof=world["asof"])
    r = pr.rows
    club1 = r[(r["tm"] == 1) & (r["gw"] == NEXT_GW)]
    assert club1["fixture"].nunique() == 2                       # double: both fixtures projected
    assert r[(r["tm"].isin([19, 20])) & (r["gw"] == NEXT_GW + 1)].empty  # blank: nothing
    mover = r[r["code"] == 3001]
    assert set(mover["tm"]) == {4}                               # projected for his current club
    new = r[r["code"] == 9999]
    assert len(new) and (new["xp"] > 0).all() and new["p_start"].iloc[0] < 0.5
    inj = r[r["code"] == world["injured"]].set_index("gw")
    assert inj.loc[NEXT_GW, "xp"] == 0 and inj.loc[NEXT_GW + 1, "xp"] > 0
    assert set(r["code"]) <= set(world["players"].index)         # codes only, never element ids
    comp = r[[c for c in r.columns if c.startswith("c_")]].sum(axis=1)
    assert np.allclose(comp, r["xp"])                             # components add up to xp


def test_projection_uses_only_the_history_it_is_given(world):
    h, up = world["hist"], world["fixtures"][world["fixtures"]["event"] == NEXT_GW]
    a = project(h[h["gameweek"] < 5], up, world["players"], BARE, teams=list(range(1, 21)), asof=world["asof"])
    later = h.copy()
    later.loc[later["gameweek"] >= 5, "expected_goals"] = 9.0
    b = project(later[later["gameweek"] < 5], up, world["players"], BARE, teams=list(range(1, 21)), asof=world["asof"])
    pd.testing.assert_series_equal(a.rows["xp"], b.rows["xp"])


def _boot(players: list[tuple[int, str, int | None]], next_gw: int) -> dict:
    return {"events": [{"id": next_gw, "is_next": True}],
            "elements": [{"code": c, "status": s, "chance_of_playing_next_round": ch} for c, s, ch in players]}


def test_flagged_out_reads_status_and_low_chance():
    boots = {5: _boot([(1, "i", 0), (2, "d", 25), (3, "d", 75), (4, "a", None), (5, "s", 0)], 5)}
    out = flagged_out(boots)
    assert set(out["code"]) == {1, 2, 5}  # injured, 25% doubtful, suspended; 75% and fit stay in
    assert set(out["gameweek"]) == {5}


def test_mark_unavailable_keeps_a_flagged_player_who_played():
    hist = pd.DataFrame({"code": [1, 1, 2], "gameweek": [4, 5, 5], "minutes": [0, 0, 90]})
    out = pd.DataFrame({"code": [1, 2], "gameweek": [5, 5]})
    got = mark_unavailable(hist, out)["unavailable"].tolist()
    assert got == [False, True, False]  # GW4 not flagged; code 2 was flagged but played 90
    assert not mark_unavailable(hist, None)["unavailable"].any()


def test_injury_spell_does_not_read_as_being_dropped(world):
    """A first-choice keeper out injured for GW4-6, fit again for GW7: masking the
    spell keeps his P(start) near a regular starter's instead of a reserve's."""
    h = world["hist"].copy()
    spell = (h["code"] == 1001) & h["gameweek"].between(4, 6)
    h.loc[spell, ["starts", "minutes"]] = 0
    out = h.loc[spell, ["code", "gameweek"]]
    marked = mark_unavailable(h, out)
    codes = pd.Index([1001])
    raw = MinutesModel.fit(h).next_match(h, codes).loc[1001, "p_start"]
    sel = selection_history(marked)
    masked = MinutesModel.fit(sel).next_match(sel, codes).loc[1001, "p_start"]
    assert raw < 0.5 and masked > 0.7, (raw, masked)


def _season_boot(first_deadline: str, next_gw: int, injured: list[int]) -> dict:
    events = [{"id": 1, "deadline_time": first_deadline, "is_next": next_gw == 1}]
    events += [{"id": g, "is_next": g == next_gw} for g in range(2, 39)]
    return {"events": events,
            "elements": [{"code": c, "status": "i", "chance_of_playing_next_round": 0} for c in injured]}


def test_deadline_boots_never_borrow_another_seasons_gameweek(tmp_path):
    """Last season has a GW5 snapshot with code 1 injured; this season has GW4 but
    no GW5. GW5 must come back missing, not filled from last season."""
    import json

    snaps = {
        "2025-09-20": _season_boot("2025-08-15T17:30:00Z", 5, injured=[1]),   # 2025-26 GW5
        "2026-09-12": _season_boot("2026-08-21T17:30:00Z", 4, injured=[2]),   # 2026-27 GW4
        "2026-09-30": _season_boot("2026-08-21T17:30:00Z", 6, injured=[3]),   # 2026-27 GW6 (>= before_gw)
    }
    for day, boot in snaps.items():
        (tmp_path / day).mkdir()
        (tmp_path / day / "bootstrap.json").write_text(json.dumps(boot))

    got = deadline_boots(6, "2026-27", snap_dir=tmp_path)
    assert sorted(got) == [4]  # GW5 is missing, so load_inputs warns about it
    hist = pd.DataFrame({"code": [1, 2], "gameweek": [5, 4], "minutes": [0, 0]})
    marked = mark_unavailable(hist, flagged_out(got))
    assert marked["unavailable"].tolist() == [False, True]  # last season's injury doesn't mask GW5


def test_boots_by_gameweek_keeps_the_latest_snapshot_per_gameweek():
    early = _season_boot("2026-08-21T17:30:00Z", 4, injured=[1])
    late = _season_boot("2026-08-21T17:30:00Z", 4, injured=[2])
    assert boots_by_gameweek([early, late], "2026-27")[4] is late
