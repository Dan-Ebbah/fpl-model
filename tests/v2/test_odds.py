"""Odds inversion, the blend fit, and the football-data plumbing."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fpl_model.sources import footballdata
from fpl_model.v2.odds import blend, devig, fit_blend, invert, market_lambdas, outcome_probs

TEAMS_2026_27 = {"ARS", "AVL", "BOU", "BRE", "BHA", "CHE", "COV", "CRY", "EVE", "FUL", "HUL", "IPS", "LEE",
                 "LIV", "MCI", "MUN", "NEW", "NFO", "SUN", "TOT"}


@pytest.mark.parametrize("lh", [0.3, 0.9, 1.5, 2.4, 3.8])
@pytest.mark.parametrize("la", [0.25, 0.8, 1.6, 3.0])
def test_inversion_round_trip(lh, la):
    ph, pd_, pa, po = outcome_probs(lh, la)
    gh, ga, res = invert(ph, pd_, pa, po)
    assert gh == pytest.approx(lh, abs=1e-4) and ga == pytest.approx(la, abs=1e-4) and res < 1e-6


def test_inversion_without_over_under():
    ph, pd_, pa, _ = outcome_probs(1.7, 1.1)
    gh, ga, _ = invert(ph, pd_, pa, None)
    assert gh == pytest.approx(1.7, abs=1e-3) and ga == pytest.approx(1.1, abs=1e-3)


def test_devig_sums_to_one_and_keeps_order():
    p = devig(1.63, 4.14, 4.75)
    assert p.sum() == pytest.approx(1.0) and p[0] > p[1] > p[2]


def test_market_lambdas_flags_unusable_rows():
    odds = pd.DataFrame({"AvgH": [1.63, np.nan, 0.9], "AvgD": [4.14, 3.0, 3.0], "AvgA": [4.75, 3.0, 3.0],
                         "Avg>2.5": [1.56, np.nan, np.nan], "Avg<2.5": [2.34, np.nan, np.nan]})
    lam = market_lambdas(odds)
    assert list(lam["ok"]) == [True, False, False]
    assert lam.loc[0, "lam_h"] > lam.loc[0, "lam_a"]


def test_blend_falls_back_to_the_model_without_odds():
    out = blend(np.array([1.2, 1.5]), np.array([np.nan, 2.0]), w=0.5, alpha=0.0)
    assert out[0] == pytest.approx(1.2) and out[1] == pytest.approx(np.sqrt(1.5 * 2.0))


def test_fit_blend_finds_the_informative_source():
    rng = np.random.default_rng(0)
    truth = rng.uniform(0.6, 2.6, 400)
    market = truth * np.exp(rng.normal(0, 0.05, 400))   # sharp
    model = truth * np.exp(rng.normal(0, 0.4, 400))     # noisy
    y = rng.poisson(truth * 3) / 3                       # xG-like target
    w, alpha, grid = fit_blend(model, market, y)
    assert w >= 0.8 and abs(alpha) < 0.1 and len(grid) == 21


def test_fit_blend_refuses_with_too_few_rows():
    w, alpha, _ = fit_blend(np.ones(10), np.ones(10), np.ones(10))
    assert (w, alpha) == (0.0, 0.0)


def test_team_name_map_covers_this_season():
    assert TEAMS_2026_27 <= set(footballdata.load_names().values())


def test_attach_matches_on_team_pair_and_date():
    odds = footballdata._with_kickoff(pd.DataFrame({
        "Date": ["02/12/2026", "02/12/2026"], "Time": ["19:30", "20:00"],
        "HomeTeam": ["Man City", "Leeds"], "AwayTeam": ["Leeds", "Man City"],
        "AvgH": [1.63, 3.0], "AvgD": [4.14, 3.0], "AvgA": [4.75, 2.5]}))
    fx = pd.DataFrame({"id": [128, 300], "team_h": [15, 13], "team_a": [13, 15],
                       "kickoff": pd.to_datetime(["2026-12-02 19:30", "2027-04-10 14:00"], utc=True)})
    m = footballdata.attach(odds, fx, {"MCI": 15, "LEE": 13})
    assert list(m["fixture"]) == [128]  # the reverse fixture is months away: not matched


def test_attach_raises_on_unknown_names():
    odds = footballdata._with_kickoff(pd.DataFrame({"Date": ["02/12/2026"], "Time": ["19:30"],
                                                    "HomeTeam": ["Atlantis"], "AwayTeam": ["Leeds"]}))
    with pytest.raises(KeyError, match="Atlantis"):
        footballdata.attach(odds, pd.DataFrame(columns=["id", "team_h", "team_a", "kickoff"]), {})


def test_season_code():
    assert footballdata.season_code("2026-27") == "2627" and footballdata.season_code("1999-00") == "9900"
