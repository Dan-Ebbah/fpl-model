"""From projections and your squad to one decision, by the rules agreed with the manager.

1. Options: rolling; every affordable single transfer among the top
   candidates per position; pairs built from the 40 best singles; and the
   MILP's best squad for 1..3 moves.
2. Each option is simulated against rolling (common random numbers): mean
   net gain, P(gain > 0), quantiles. Hits cost `hit_cost` per move beyond
   the free transfers.
3. A hit is allowed only if the option beats the best hit-free option in at
   least `hit_p` of simulations (agreed: 70%).
4. Candidates need P(gain > 0) ≥ `cand_p`. The highest mean wins; options
   within `tie_xp` of it are a tie, broken by the ownership-weighted gain
   (points the field around you doesn't get, which is what a rank climber
   wants). Ownership never outweighs a real expected-points edge.
5. Captain: highest xP next gameweek; within `cap_band` of the top, the
   lower-owned candidate. Vice: the next highest.
6. Keeper: the auto-sub formula decides which keeper starts.
7. Chips (bench boost, triple captain, free hit): far from the half-season
   deadline, play only in the peak week of the chip window, above an absolute
   floor (free hit is never played this way: it is for blanks the projection
   can't see). Close to the deadline, when the weeks left are at most the
   chips left + `chip_slack`, the chips are scheduled jointly so none expires
   unplayed; see `chips.py`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations

import numpy as np
import pandas as pd

from ..optimizer import optimize_squad, select_pool
from ..rules import HIT_COST, MAX_PER_CLUB, SQUAD_SHAPE
from . import chips as chip_plan
from .lineup import bench_order, best_xi
from .simulate import Simulator, VarianceModel

CHIP_NAMES = {"bboost": "Bench Boost", "3xc": "Triple Captain", "freehit": "Free Hit"}


@dataclass(frozen=True)
class DecisionRules:
    horizon: int = 6            # gameweeks the transfer gain is measured over
    hit_p: float = 0.70         # P(beats the best hit-free option) a hit needs
    cand_p: float = 0.50        # P(beats rolling) any option needs
    tie_xp: float = 1.0         # options this close in mean gain are a tie
    cap_band: float = 0.3       # captain candidates this close are a tie, broken by lower ownership
    bench_weight: float = 0.1   # bench xP counted in squad value (cover for non-starters)
    top_per_pos: int = 45       # incoming candidates per position for the single-move search
    pair_from: int = 40         # pairs are built from this many best singles
    milp_k: tuple[int, ...] = (1, 2, 3)
    chips: tuple[str, ...] = ("bboost", "3xc", "freehit")
    bb_min: float = 15.0        # bench xP floor for bench boost
    tc_ratio: float = 1.10      # TC this week only if its captain xP beats every other week's by 10%
    chip_slack: int = 2         # schedule chips jointly once weeks left <= chips left + this
    chip_tie: float = 1.0       # chip schedules this close in total xP are a tie, broken by playing sooner
    sims: int = 10_000
    hit_cost: float = HIT_COST


@dataclass
class Option:
    label: str
    outs: tuple[int, ...]
    ins: tuple[int, ...]
    hits: float = 0.0
    source: str = ""


@dataclass
class Decision:
    gw: int
    horizon: list[int]
    choice: Option
    squad: list[int]
    options: pd.DataFrame          # one row per option: E[net gain], P(gain>0), quantiles, rank-weighted gain
    singles: pd.DataFrame
    hit_test: pd.DataFrame
    xi: list[int]
    bench: list[int]
    captain: int
    vice: int
    captain_table: pd.DataFrame
    gk_table: pd.DataFrame
    gk_start: int
    chip_table: pd.DataFrame
    chips: dict[str, str]
    bank_after: float
    notes: list[str] = field(default_factory=list)


def _legal(squad: list[int], players: pd.DataFrame) -> bool:
    if len(set(squad)) != 15:
        return False
    shape = players.loc[squad, "POS"].value_counts().to_dict()
    return shape == dict(SQUAD_SHAPE) and players.loc[squad, "TEAM"].value_counts().max() <= MAX_PER_CLUB


def _free_hit_gain(squad: list[int], sell: dict[int, float], bank: float, g: int, players: pd.DataFrame,
                   xp: pd.DataFrame, pos: dict[int, str], rules: DecisionRules) -> float:
    """XI+captain xP of the best one-week squad the budget buys, minus the current squad's, in `g`."""
    budget = {c: sell.get(c, float(players.at[c, "price"])) for c in squad}
    pool = select_pool(players, xp[g], keep=set(squad))
    s = optimize_squad(pool, xp.loc[pool.index, [g]], current=budget, bank=bank, free_transfers=15,
                       hit_cost=rules.hit_cost, max_transfers=None, ft_value=0.0, bench_weight=rules.bench_weight)
    fh = list(s.squad.index)
    _, _, fh_tot, _ = best_xi(fh, {c: float(xp.at[c, g]) for c in fh}, pos)
    _, _, own_tot, _ = best_xi(squad, {c: float(xp.at[c, g]) for c in squad}, pos)
    return max(0.0, fh_tot - own_tot)


def decide(squad: list[int], sell: dict[int, float], bank: float, free_transfers: int, gw: int,
           players: pd.DataFrame, xp: pd.DataFrame, var: VarianceModel, avail_next: pd.Series | None = None,
           chips_available: list[str] | None = None, rules: DecisionRules = DecisionRules(),
           seed: int = 0) -> Decision:
    """The decision for the deadline of `gw`.

    players: indexed by code with FPL_Name, TEAM, POS, price, own (fraction).
    xp: expected points, index code, columns gameweeks (gw onward). Owned
    players must be in both. `sell` is the selling price of each owned player.
    """
    name = players["FPL_Name"].to_dict()
    pos = players["POS"].to_dict()
    last = int(max(xp.columns))
    H = [g for g in range(gw, gw + rules.horizon) if g in xp.columns]
    chip_end = 19 if gw <= 19 else 38
    W = [g for g in range(gw, min(chip_end, last) + 1)]
    sim_gws = sorted(set(H) | set(W))
    cur = list(squad)
    notes: list[str] = []

    def value(sq: list[int], gws=H) -> float:
        out = 0.0
        for g in gws:
            v = {c: float(xp.at[c, g]) for c in sq}
            _, _, x, b = best_xi(sq, v, pos)
            out += x + rules.bench_weight * b
        return out

    def hits(n: int) -> float:
        return max(0, n - free_transfers) * rules.hit_cost

    cur_val = value(cur)
    # --- exhaustive singles among the top candidates per position
    window = xp[H].sum(axis=1)
    pool = select_pool(players, window, keep=set(cur))
    top = {p: list(window.reindex(pool.index[pool["POS"] == p]).nlargest(rules.top_per_pos).index)
           for p in SQUAD_SHAPE}
    clubs = players.loc[cur, "TEAM"].value_counts().to_dict()
    singles = []
    for o in cur:
        for i in top[pos[o]]:
            if i in cur or players.at[i, "price"] > sell[o] + bank + 1e-9:
                continue
            cc = dict(clubs)
            cc[players.at[o, "TEAM"]] -= 1
            if cc.get(players.at[i, "TEAM"], 0) + 1 > MAX_PER_CLUB:
                continue
            sq = [c for c in cur if c != o] + [i]
            singles.append({"out": o, "in": i, "gain": value(sq) - cur_val, "cost": players.at[i, "price"] - sell[o]})
    S1 = pd.DataFrame(singles, columns=["out", "in", "gain", "cost"]).sort_values("gain", ascending=False)
    pairs = []
    for a, b in combinations(S1.head(rules.pair_from).to_dict("records"), 2):
        if a["out"] == b["out"] or a["in"] == b["in"] or a["cost"] + b["cost"] > bank + 1e-9:
            continue
        sq = [c for c in cur if c not in (a["out"], b["out"])] + [a["in"], b["in"]]
        if players.loc[sq, "TEAM"].value_counts().max() > MAX_PER_CLUB:
            continue
        pairs.append({"outs": (a["out"], b["out"]), "ins": (a["in"], b["in"]), "gain": value(sq) - cur_val})
    S2 = pd.DataFrame(pairs, columns=["outs", "ins", "gain"]).sort_values("gain", ascending=False)

    # --- MILP options (rules solver over the same xP)
    milp = {}
    for k in rules.milp_k:
        s = optimize_squad(pool, xp.loc[pool.index, H], current=sell, bank=bank, free_transfers=free_transfers,
                           hit_cost=rules.hit_cost, max_transfers=k, ft_value=0.0, bench_weight=rules.bench_weight)
        if s.n_transfers:
            milp[k] = Option(f"MILP k≤{k}: " + ", ".join(f"{name[o]}→{name[i]}" for o, i in
                                                       zip(s.transfers_out, s.transfers_in)),
                             tuple(s.transfers_out), tuple(s.transfers_in), hits(s.n_transfers), "milp")

    options = [Option("roll (0 moves)", (), (), 0.0, "roll")]
    for r in S1.head(6).to_dict("records"):  # "in" is a keyword, so no itertuples here
        options.append(Option(f"1: {name[r['out']]}→{name[r['in']]}", (r["out"],), (r["in"],), hits(1), "single"))
    for r in S2.head(6).itertuples():
        (o1, o2), (i1, i2) = r.outs, r.ins
        options.append(Option(f"2: {name[o1]}→{name[i1]} + {name[o2]}→{name[i2]}", (o1, o2), (i1, i2), hits(2), "pair"))
    seen = {(frozenset(o.outs), frozenset(o.ins)) for o in options}
    for o in milp.values():
        if (frozenset(o.outs), frozenset(o.ins)) not in seen:
            options.append(o)
            seen.add((frozenset(o.outs), frozenset(o.ins)))

    # --- simulate
    sim_codes = sorted(set(cur) | {c for o in options for c in o.ins})
    sim = Simulator(xp.loc[sim_codes, sim_gws], players["TEAM"].to_dict(), pos, var, n=rules.sims, seed=seed)
    own = players["own"].to_dict()

    def squad_of(o: Option) -> list[int]:
        return [c for c in cur if c not in o.outs] + list(o.ins)

    def rank_value(sq: list[int]) -> float:
        out = 0.0
        for g in H:
            v = {c: float(xp.at[c, g]) for c in sq}
            xi, cap, _, _ = best_xi(sq, v, pos)
            out += sum(v[c] * (1 - own.get(c, 0.0)) for c in xi) + v[cap] * (1 - own.get(cap, 0.0))
        return out

    roll = sim.points(cur, H)
    rv0 = rank_value(cur)
    sims, rows = {}, []
    for o in options:
        d = sim.points(squad_of(o), H) - o.hits - roll
        sims[o.label] = d
        rows.append({"option": o.label, "moves": len(o.outs), "hits": o.hits, "E[net gain]": d.mean(),
                     "P(gain>0)": (d > 0).mean(), "p10": np.quantile(d, .1), "p50": np.median(d),
                     "p90": np.quantile(d, .9), "rank-weighted gain": rank_value(squad_of(o)) - rv0 - o.hits})
    OPT = pd.DataFrame(rows).set_index("option")

    # --- hit rule: a hit option must beat the best hit-free option in ≥ hit_p of simulations
    free = OPT[OPT["hits"] == 0]
    best_free = free["E[net gain]"].idxmax()
    ht = []
    for o in options:
        if o.hits > 0:
            d = sims[o.label] - sims[best_free]
            ht.append({"option": o.label, "vs": best_free, "E[Δ]": d.mean(), "P(Δ>0)": (d > 0).mean(),
                       "allowed": bool((d > 0).mean() >= rules.hit_p)})
    HT = pd.DataFrame(ht, columns=["option", "vs", "E[Δ]", "P(Δ>0)", "allowed"])
    allowed_hits = set(HT.loc[HT["allowed"], "option"])

    cands = OPT[(OPT["P(gain>0)"] >= rules.cand_p) & (OPT.index != "roll (0 moves)")
                & ((OPT["hits"] == 0) | OPT.index.isin(allowed_hits))]
    if cands.empty:
        label = "roll (0 moves)"
    else:
        top_e = cands["E[net gain]"].max()
        label = cands[cands["E[net gain]"] >= top_e - rules.tie_xp]["rank-weighted gain"].idxmax()
    choice = next(o for o in options if o.label == label)
    new = squad_of(choice)
    assert _legal(new, players), f"illegal squad from option {label!r}"
    spend = sum(players.at[i, "price"] for i in choice.ins) - sum(sell[o] for o in choice.outs)
    assert spend <= bank + 1e-9, (label, spend)

    # --- line-up, captain, vice for this gameweek
    v = {c: float(xp.at[c, gw]) for c in new}
    xi, cap, _, _ = best_xi(new, v, pos)
    cand = sorted(xi, key=lambda c: -v[c])[:6]
    best_in_xi = np.array(xi)[np.stack([sim.player(c, gw) for c in xi], axis=1).argmax(axis=1)]
    CAP = pd.DataFrame([{"code": c, "player": name[c], "team": players.at[c, "TEAM"], "xP": v[c],
                         "P(≥10)": float((sim.player(c, gw) >= 10).mean()),
                         "P(top in XI)": float((best_in_xi == c).mean()), "own": own.get(c, 0.0)}
                        for c in cand]).set_index("code")
    close = CAP[CAP["xP"] >= CAP["xP"].max() - rules.cap_band]
    captain = int(close["own"].idxmin()) if len(close) > 1 else int(CAP["xP"].idxmax())
    vice = int(CAP.drop(captain)["xP"].idxmax())

    # --- keeper with auto-sub: E[start c] = p·xP(c | plays) + (1 − p)·xP(other)
    gks = [c for c in new if pos[c] == "GK"]
    gk_rows = []
    for c in gks:
        other = next(o for o in gks if o != c)
        p = float(avail_next.get(c, 1.0)) if avail_next is not None else 1.0
        cond = v[c] / p if p > 0 else 0.0
        gk_rows.append({"code": c, "start": name[c], "P(plays)": p, "xP if plays": cond,
                        "E[GK pts] with auto-sub": p * cond + (1 - p) * v[other]})
    GKT = pd.DataFrame(gk_rows).set_index("code")
    gk_start = int(GKT["E[GK pts] with auto-sub"].idxmax())
    xi = [gk_start if pos[c] == "GK" else c for c in xi]
    if captain not in xi or vice not in xi:  # the armband was on the keeper the auto-sub rule benched
        order = sorted(xi, key=lambda c: -v[c])
        captain = captain if captain in xi else order[0]
        vice = vice if vice in xi and vice != captain else next(c for c in order if c != captain)
    bench = bench_order(new, xi, v, pos)

    # --- chips over the window
    avail_chips = [c for c in rules.chips if chips_available is None or c in chips_available]
    chip_rows = []
    for g in W:
        vg = {c: float(xp.at[c, g]) for c in new}
        _, cg, xtot, btot = best_xi(new, vg, pos)
        chip_rows.append({"GW": g, "captain": name[cg], "cap xP (TC value)": vg[cg],
                          "cap p90": float(np.quantile(sim.player(cg, g), .9)) if cg in sim.col else np.nan,
                          "bench xP (BB value)": btot, "XI+C xP": xtot})
    CHIP = pd.DataFrame(chip_rows).set_index("GW")
    chips = {}
    if chip_plan.under_pressure(len(W), len(avail_chips), rules.chip_slack):
        values = pd.DataFrame(index=CHIP.index)
        if "bboost" in avail_chips:
            values["bboost"] = CHIP["bench xP (BB value)"]
        if "3xc" in avail_chips:
            values["3xc"] = CHIP["cap xP (TC value)"]
        if "freehit" in avail_chips:
            CHIP["FH gain"] = [_free_hit_gain(new, sell, bank - spend, g, players, xp, pos, rules) for g in W]
            values["freehit"] = CHIP["FH gain"]
            if choice.outs:  # a free hit reverts this week's transfers, so it can't share a week with them
                values.loc[gw, "freehit"] = float("-inf")
        plan = chip_plan.schedule(values, rules.chip_tie)
        for c, g in plan.items():
            if g == gw:
                chips[c] = f"PLAY ({values.at[g, c]:.1f} xP)"
            elif g is None:
                chips[c] = "unplayed (no week left for it)"
            else:
                chips[c] = f"hold (scheduled GW{g}, {values.at[g, c]:.1f} xP)"
        last_week = W[-1]
        notes.append(f"{len(avail_chips)} chips left and {len(W)} weeks until they expire after GW{last_week}: "
                     "chips scheduled jointly, one per week, ties broken by playing sooner")
    else:
        if "bboost" in avail_chips:
            peak = int(CHIP["bench xP (BB value)"].idxmax())
            play = peak == gw and CHIP.at[gw, "bench xP (BB value)"] >= rules.bb_min
            chips["bboost"] = "PLAY" if play else f"hold (peak GW{peak}, {CHIP['bench xP (BB value)'].max():.1f} xP)"
        if "3xc" in avail_chips:
            peak = int(CHIP["cap xP (TC value)"].idxmax())
            others = CHIP["cap xP (TC value)"].drop(gw)
            play = peak == gw and (others.empty or CHIP.at[gw, "cap xP (TC value)"] >= rules.tc_ratio * others.max())
            chips["3xc"] = "PLAY" if play else f"hold (peak GW{peak}, {CHIP.loc[peak, 'captain']} {CHIP['cap xP (TC value)'].max():.1f} xP)"
        if "freehit" in avail_chips:
            chips["freehit"] = "hold (for a blank gameweek)"

    S1v = S1.head(15).assign(out_name=lambda d: d["out"].map(name), in_name=lambda d: d["in"].map(name),
                             in_team=lambda d: d["in"].map(players["TEAM"]), in_own=lambda d: d["in"].map(own))
    return Decision(gw=gw, horizon=H, choice=choice, squad=new, options=OPT, singles=S1v, hit_test=HT,
                    xi=xi, bench=bench, captain=captain, vice=vice, captain_table=CAP, gk_table=GKT,
                    gk_start=gk_start, chip_table=CHIP, chips=chips, bank_after=round(bank - spend, 1), notes=notes)
