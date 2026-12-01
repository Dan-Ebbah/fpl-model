"""Decision layer: line-ups, auto-subs, the simulator, the agreed rules, and decision regret."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fpl_model.decide.decision import DecisionRules, decide
from fpl_model.decide.lineup import auto_subs, bench_order, best_xi
from fpl_model.decide.simulate import Simulator, VarianceModel
from fpl_model.regret import squad_regret

POS = {1: "GK", 2: "GK", **{i: "DEF" for i in range(3, 8)}, **{i: "MID" for i in range(8, 13)},
       **{i: "FWD" for i in range(13, 16)}}
SQUAD = list(range(1, 16))


def test_best_xi_picks_a_legal_formation_and_the_top_captain():
    v = {c: float(c) for c in SQUAD}  # forwards highest
    xi, cap, total, bench = best_xi(SQUAD, v, POS)
    counts = pd.Series([POS[c] for c in xi]).value_counts()
    assert len(xi) == 11 and counts["GK"] == 1 and counts["DEF"] >= 3 and counts["FWD"] <= 3
    assert cap == 15 and total == pytest.approx(sum(v[c] for c in xi) + 15)
    assert bench == pytest.approx(sum(v.values()) - (total - 15))


def test_auto_subs_keep_the_formation_legal():
    v = {c: float(c) for c in SQUAD}
    xi, _, _, _ = best_xi(SQUAD, v, POS)
    bench = bench_order(SQUAD, xi, v, POS)
    played = {c: True for c in SQUAD}
    defenders = [c for c in xi if POS[c] == "DEF"]
    played[defenders[0]] = False              # a starting defender doesn't play
    team = auto_subs(xi, bench, played, POS)
    assert defenders[0] not in team
    assert sum(POS[c] == "DEF" for c in team) >= 3
    keeper, reserve = xi[0], next(c for c in SQUAD if POS[c] == "GK" and c != xi[0])
    team = auto_subs(xi, bench, {**played, keeper: False}, POS)
    assert reserve in team and keeper not in team  # only the reserve keeper replaces the keeper


def test_simulator_common_random_numbers_pair_exactly():
    xp = pd.DataFrame({7: [float(c % 7) for c in SQUAD]}, index=SQUAD)
    sim = Simulator(xp, {c: f"C{c % 4}" for c in SQUAD}, POS, VarianceModel(), n=2000, seed=1)
    a, b = sim.points(SQUAD, [7]), sim.points(list(SQUAD), [7])
    assert np.array_equal(a, b)
    assert abs(a.mean() - best_xi(SQUAD, xp[7].to_dict(), POS)[2]) < 1.0  # centred near the XI's xP


def test_variance_model_fit_has_floors():
    rows = pd.DataFrame({"POS": ["MID"] * 50, "xp": np.linspace(0, 8, 50), "points": np.linspace(0, 8, 50)})
    vm = VarianceModel.fit(rows)
    assert vm.by_pos["MID"] == (0.3, 0.5)  # perfect fit: clipped to the floors, never zero variance


def _market(n_extra: int = 30):
    """15 owned + extras; extra player 101 (MID) is clearly better than owned MID 8."""
    rows = []
    for c in SQUAD:
        rows.append({"Code": c, "FPL_Name": f"own{c}", "TEAM": f"C{c % 5}", "POS": POS[c], "price": 5.0, "own": 0.1})
    for k in range(n_extra):
        c = 100 + k
        rows.append({"Code": c, "FPL_Name": f"buy{c}", "TEAM": f"X{k % 6}", "POS": ["GK", "DEF", "MID", "FWD"][k % 4],
                     "price": 5.0, "own": 0.05})
    players = pd.DataFrame(rows).set_index("Code")
    gws = list(range(7, 20))
    xp = pd.DataFrame(3.0, index=players.index, columns=gws)
    xp.loc[8] = 1.0
    players.loc[101, "POS"] = "MID"
    xp.loc[101] = 6.0            # MID upgrade worth ~5 xP a week
    return players, xp


def test_decide_takes_the_clear_free_upgrade_and_respects_rules():
    players, xp = _market()
    sell = {c: 5.0 for c in SQUAD}
    d = decide(SQUAD, sell, 0.5, 1, 7, players, xp, VarianceModel(), rules=DecisionRules(sims=2000), seed=3)
    assert d.choice.outs == (8,) and d.choice.ins == (101,) and d.choice.hits == 0
    assert len(set(d.squad)) == 15 and d.bank_after == 0.5
    assert d.captain in d.xi and d.vice in d.xi and d.captain != d.vice
    assert set(d.chip_table.index) == set(range(7, 20))


def test_hits_need_the_seventy_percent_rule():
    players, xp = _market()
    sell = {c: 5.0 for c in SQUAD}
    # a second, marginal upgrade (+0.2 a week) would need a -4 with one free transfer
    xp.loc[9] = 2.9
    xp.loc[105] = 3.1
    players.loc[105, "POS"] = "MID"
    d = decide(SQUAD, sell, 0.5, 1, 7, players, xp, VarianceModel(), rules=DecisionRules(sims=2000), seed=3)
    assert d.choice.hits == 0
    assert (~d.hit_test["allowed"]).all() or d.hit_test.empty


def test_captain_band_prefers_lower_ownership():
    players, xp = _market()
    players.loc[[13, 14], "own"] = [0.8, 0.05]
    xp.loc[13, 7], xp.loc[14, 7] = 7.0, 6.85     # within the 0.3 band
    d = decide(SQUAD, {c: 5.0 for c in SQUAD}, 0.0, 0, 7, players, xp, VarianceModel(),
               rules=DecisionRules(sims=1000), seed=0)
    assert d.captain == 14 and d.vice == 13


def test_squad_regret_on_a_hand_built_case():
    xp = {c: 1.0 for c in SQUAD}
    xp[15] = 9.0                       # model captains player 15
    pts = {c: 2.0 for c in SQUAD}
    pts[15], pts[14] = 1.0, 12.0       # but 14 hauled
    played = {c: True for c in SQUAD}
    r = squad_regret(SQUAD, xp, pts, played, POS)
    assert r["cap_regret"] == pytest.approx(12.0 - 1.0)
    assert r["xi_regret"] >= r["cap_regret"] - 1e-9 and r["hindsight"] >= r["realised"]
