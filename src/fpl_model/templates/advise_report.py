# %% [markdown]
# # FPL decision report
#
# Written by `fpl advise`. This notebook reads **only** the bundle saved next to it, so every number
# below is the one the decision was made from, and the last cell re-derives the choice from these
# tables and asserts it matches what was printed.

# %%
import json
from pathlib import Path

import pandas as pd

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 40)
pd.set_option("display.float_format", "{:.2f}".format)
BUNDLE = None
B = Path(BUNDLE)
meta = json.loads((B / "meta.json").read_text())
dec = json.loads((B / "decision.json").read_text())
players = pd.read_parquet(B / "players.parquet").set_index("Code")
name = players["FPL_Name"].to_dict()
print(f"GW{meta['gw']} | deadline {meta['deadline']} | generated {meta['generated']} | git {meta['git']}")
print(f"data through GW{meta['dataset_last_gw']} | odds for {meta['odds_fixtures_next_gw']} GW{meta['gw']} fixtures | "
      f"free transfers {meta['free_transfers']} | bank £{meta['bank']}m | seed {meta['seed']}, {meta['sims']} sims")
for n in meta["notes"]:
    print("note:", n)

# %% [markdown]
# ## 1. Model inputs
#
# **Team strength.** A Poisson GLM on team-match xG gives `att_mult` (xG for, against an average opponent)
# and `def_mult` (xG conceded; below 1 is good). Bookmaker λ is blended in on the log scale with weight
# `w`, fitted walk-forward on realised team xG over the `n` past team-matches that had odds.

# %%
print("odds blend:", meta["blend"], "| model params:", meta["params"])
pd.read_parquet(B / "team_form.parquet").set_index("tm").sort_values("att_mult", ascending=False)[
    ["games", "xg", "exp_xg", "att_raw", "att_mult", "xgc", "exp_xgc", "def_raw", "def_mult"]]

# %% [markdown]
# **Walk-forward check of team λ.** Each past week was predicted from earlier weeks only (`lam` = GLM;
# `lam_mkt` = market where odds existed), binned by the GLM's prediction, against the xG that happened.

# %%
lp = B / "lambda_pairs.parquet"
if lp.exists():
    pairs = pd.read_parquet(lp)
    pairs["bin"] = pd.qcut(pairs["lam"], 5)
    cols = ["lam", "xg"] + (["lam_mkt"] if "lam_mkt" in pairs else [])
    display(pairs.groupby("bin", observed=True)[cols].mean())

# %% [markdown]
# ## 2. Your players this gameweek, by scoring category (after availability)

# %%
rows = pd.read_parquet(B / "projection_rows.parquet")
gw = dec["gw"]
mine = rows[(rows["code"].isin(dec["squad"])) & (rows["gw"] == gw)]
comp = [c for c in mine.columns if c.startswith("c_")]
t = mine.groupby("code")[comp + ["xp"]].sum().join(mine.groupby("code")[["p_start", "avail", "lam_for", "lam_against"]].mean())
t.index = t.index.map(name)
t.sort_values("xp", ascending=False)

# %% [markdown]
# ## 3. Transfer options
#
# Every option simulated against rolling on common random numbers. Hits are included in the net gain.
# The best single moves are listed first so the runners-up are visible.

# %%
display(pd.read_parquet(B / "singles.parquet")[["out_name", "in_name", "in_team", "cost", "in_own", "gain"]])
opts = pd.read_parquet(B / "options.parquet").set_index("option")
opts.sort_values("E[net gain]", ascending=False)

# %%
ht = pd.read_parquet(B / "hit_test.parquet")
print("Hit rule: a hit option must beat the best hit-free option in at least", meta["rules"]["hit_p"], "of simulations.")
ht

# %% [markdown]
# ## 4. Captain, keeper, chips

# %%
display(pd.read_parquet(B / "captain.parquet").set_index("player"))
display(pd.read_parquet(B / "gk.parquet").set_index("start"))
pd.read_parquet(B / "chips.parquet").set_index("GW")

# %% [markdown]
# ## 5. Track record: decision regret on the archived elite squads
#
# Points per squad-gameweek lost to the best XI + captain in hindsight (lower is better), with the
# difference from the workbook port and a 90% interval over gameweeks.

# %%
rg = B / "regret.parquet"
pd.read_parquet(rg).set_index("variant") if rg.exists() else "no backtest decisions stored yet: run `fpl backtest`"

# %% [markdown]
# ## 6. Re-check the decision from these tables

# %%
r = meta["rules"]
cands = opts[(opts["P(gain>0)"] >= r["cand_p"]) & (opts.index != "roll (0 moves)")]
allowed = set(ht.loc[ht["allowed"], "option"]) if len(ht) else set()
cands = cands[(cands["hits"] == 0) | cands.index.isin(allowed)]
if cands.empty:
    choice = "roll (0 moves)"
else:
    tie = cands[cands["E[net gain]"] >= cands["E[net gain]"].max() - r["tie_xp"]]
    choice = tie["rank-weighted gain"].idxmax()
assert choice == dec["choice"]["label"], (choice, dec["choice"]["label"])
print("decision re-derived from the bundle:", choice)
print("captain", name[dec["captain"]], "| vice", name[dec["vice"]], "| keeper", name[dec["gk_start"]])
print("XI:", ", ".join(name[c] for c in dec["xi"]))
print("bench:", ", ".join(name[c] for c in dec["bench"]))
print("chips:", dec["chips"])
