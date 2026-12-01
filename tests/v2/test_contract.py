"""The v2 Pipeline honours the contract the CLI, web UI, explainer and optimizer read."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fpl_model.contract import Pipeline
from fpl_model.explain import category_breakdown
from fpl_model.optimizer import optimize_squad, select_pool
from fpl_model.plan import squad_frame
from fpl_model.scorers import scorer_table
from fpl_model.v2.adapter import PPTS_COLS, fixture_slots, to_model_table, to_ppts
from fpl_model.v2.params import V2Params
from fpl_model.v2.project import project
from fpl_model.v2.team_model import team_form_table

NEXT_GW = 7


@pytest.fixture(scope="module")
def pipe(world) -> Pipeline:
    up = world["fixtures"][world["fixtures"]["event"] >= NEXT_GW]
    proj = project(world["hist"], up, world["players"], V2Params(use_odds=False), teams=list(range(1, 21)),
                   asof=world["asof"])
    short = {t["id"]: t["short_name"] for t in world["boot"]["teams"]}
    return Pipeline(ppts=to_ppts(proj, world["boot"], world["fixtures_raw"], range(NEXT_GW, NEXT_GW + 2)),
                    model=to_model_table(proj, world["boot"]), team_form=team_form_table(proj.ratings, world["hist"], short),
                    boot=world["boot"], projection=proj)


def test_columns_and_ranges(pipe):
    pp = pipe.ppts
    assert list(pp.columns) == PPTS_COLS
    assert pp["Start %"].between(0, 1).all() and (pp["H/A"] == 1.0).all()
    blank = pp["VS"] == "-"
    assert (pp.loc[blank, "TRUE TOTAL"] == 0).all()
    assert not pp[["TRUE TOTAL", "IF START TOTAL", "exp_goals", "CS%"]].isna().any().any()


def test_category_breakdown_sums_to_true_total(pipe):
    pp = pipe.ppts
    for code in pp["Code"].drop_duplicates().sample(40, random_state=1):
        rows = pp[(pp["Code"] == code) & (pp["VS"] != "-")]
        if rows.empty:
            continue
        cb = category_breakdown(rows)
        assert sum(cb.values()) == pytest.approx(rows["TRUE TOTAL"].sum(), abs=1e-9)
        assert cb["minutes"] >= -1e-9  # the residual is appearance points, never negative


def test_ppts_totals_match_the_projection(pipe):
    by_gw = pipe.ppts.groupby(["Code", "gw"])["TRUE TOTAL"].sum()
    proj = pipe.projection.rows.groupby(["code", "gw"])["xp"].sum()
    joined = pd.concat([by_gw.rename("ppts"), proj.rename("proj")], axis=1).dropna()
    assert len(joined) and np.allclose(joined["ppts"], joined["proj"])


def test_double_gameweek_uses_both_slots(pipe):
    club1 = pipe.ppts[(pipe.ppts["TEAM"] == "T01") & (pipe.ppts["gw"] == NEXT_GW)]
    assert set(club1["slot"]) == {1, 2} and (club1["VS"] != "-").all()


def test_slots_follow_fixture_order(world):
    slots = fixture_slots(world["fixtures_raw"])
    gw7_club1 = sorted(v for (f, t), v in slots.items() if t == 1 and
                       world["fixtures"].set_index("id").at[f, "event"] == NEXT_GW)
    assert gw7_club1 == [1, 2]


def test_optimizer_and_scorers_run_on_v2(pipe, world):
    prices = pd.Series({e["code"]: e["now_cost"] / 10 for e in world["boot"]["elements"]})
    players, xp = squad_frame(pipe.ppts, prices, NEXT_GW, NEXT_GW + 1)
    pool = select_pool(players, xp.sum(axis=1))
    sol = optimize_squad(pool, xp.loc[pool.index])
    assert sol.status == "Optimal" and len(sol.squad) == 15
    table = scorer_table(pipe.ppts, NEXT_GW)
    assert table["P(goal)"].between(0, 1).all() and len(table) > 100


def test_model_table_has_what_explain_reads(pipe):
    m = pipe.model
    for col in ["Code", "POS2", "PS Starts", "Season Starts", "Season Mins", "xG90 prior", "xG90 season",
                "xG90 group", "xG90 used", "LF G+A Mins"]:
        assert col in m.columns
    assert m.attrs["starts_label"] == "this season"


def test_team_form_shape(pipe):
    f = pipe.team_form
    assert {"games", "xg", "exp_xg", "att_raw", "att_mult", "xgc", "exp_xgc", "def_raw", "def_mult"} <= set(f.columns)
    assert f.index.str.isupper().all() and (f["games"] > 0).all()
