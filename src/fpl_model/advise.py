"""`fpl advise`: this week's decision, with the evidence written next to it.

fetch (live bootstrap, your squad, season data, odds) -> v2 projection ->
decide (options, simulation, the agreed rules) -> print the decision with
the explainer's reasons -> write a bundle (parquet + json) and an executed
report notebook that reads only that bundle and re-checks the decision.
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd

from . import api, backtest, explain, team as team_mod
from .decide.decision import CHIP_NAMES, Decision, DecisionRules, decide
from .decide.simulate import VarianceModel
from .paths import REPO_DIR
from .pipeline import build_pipeline, player_prices
from .plan import plan_transfers, squad_frame
from .rules import LAST_GW

REPORTS_DIR = REPO_DIR / "reports"
TEMPLATE = Path(__file__).with_name("templates") / "advise_report.py"


@dataclass
class AdviseResult:
    decision: Decision
    bundle: Path | None
    report: Path | None
    reasons: dict[str, list[str]]
    text: str


def variance_model() -> VarianceModel:
    """Residual spread from the stored backtest's v2 rows; defaults if there are none yet."""
    if not backtest.RESULTS_PATH.exists():
        return VarianceModel()
    t = pd.read_parquet(backtest.RESULTS_PATH)
    rows = t[t["variant"] == backtest.LIVE_VARIANT]
    return VarianceModel.fit(rows[["POS", "xp", "points"]]) if len(rows) else VarianceModel()


def _owned_frame(my: team_mod.MyTeam, players: pd.DataFrame, xp: pd.DataFrame, notes: list[str]):
    """Owned players the projection lacks (left the league, no price) are kept at 0 xP."""
    add = [p for p in my.picks if p.code not in players.index]
    for p in add:
        notes.append(f"{p.name} has no projection (not in the live player list): treated as 0 xP")
    if add:
        players = pd.concat([players, pd.DataFrame(
            [{"FPL_Name": p.name, "TEAM": p.team, "POS": p.pos, "price": p.now, "own": 0.0} for p in add],
            index=pd.Index([p.code for p in add], name="Code"))])
        xp = xp.reindex(players.index).fillna(0.0)
    return players, xp


def format_decision(d: Decision, players: pd.DataFrame, my: team_mod.MyTeam, deadline: str,
                    reasons: dict[str, list[str]], notes: list[str], free_transfers: int) -> str:
    name = players["FPL_Name"].to_dict()
    pos = players["POS"].to_dict()
    o = d.options.loc[d.choice.label]
    lines = ["=" * 76, f"GW{d.gw} DECISION  (entry {my.entry_id}, deadline {deadline})", "=" * 76]
    if d.choice.outs:
        for out, inn in zip(d.choice.outs, d.choice.ins):
            lines.append(f"  TRANSFER  {name[out]:<18} -> {name[inn]:<18} ({players.at[inn, 'TEAM']}, "
                         f"£{players.at[inn, 'price']:.1f}m, owned {players.at[inn, 'own']:.0%})")
    else:
        lines.append("  TRANSFERS: none, roll the free transfer(s)")
    lines.append(f"  hits: {int(d.choice.hits)} pts | bank after £{d.bank_after:.1f}m | free transfers {free_transfers}"
                 + (f" (API reconstruction says {my.free_transfers})" if free_transfers != my.free_transfers else ""))
    lines.append(f"  E[net gain GW{d.horizon[0]}-{d.horizon[-1]}] {o['E[net gain]']:+.1f} xP vs rolling | "
                 f"P(beats rolling) {o['P(gain>0)']:.0%} | p10/p90 {o['p10']:+.1f}/{o['p90']:+.1f}")
    lines.append(f"  CAPTAIN {name[d.captain]} | VICE {name[d.vice]}")
    order = {"GK": 0, "DEF": 1, "MID": 2, "FWD": 3}
    xi = sorted(d.xi, key=lambda c: order[pos[c]])
    lines.append("  XI    : " + ", ".join(name[c] for c in xi))
    lines.append("  BENCH : " + ", ".join(name[c] for c in d.bench) + "  (in auto-sub order)")
    if d.chips:
        lines.append("  CHIPS : " + " | ".join(f"{CHIP_NAMES[k]} {v}" for k, v in d.chips.items()))
    for label, why in reasons.items():
        lines.append(f"\n  Why {label}:")
        lines.extend(f"    - {w}" for w in why)
    for n in notes + d.notes:
        lines.append(f"  note: {n}")
    return "\n".join(lines)


def _reasons(pipe, prices, my, d: Decision, players: pd.DataFrame) -> dict[str, list[str]]:
    """The explainer's sentences for the chosen transfers (the plan is pinned to the decision's moves)."""
    if not d.choice.outs:
        return {}
    plan = plan_transfers(pipe.ppts, prices, my, to_gw=d.horizon[-1], max_transfers=len(d.choice.outs),
                          locks=set(d.choice.ins), excludes=set(d.choice.outs), ft_value=0.0)
    explain.explain_plan(plan, pipe, prices, ft_value=0.0)
    return {f"{t['out']} -> {t['in']}": t.get("why", []) for t in plan.transfers}


def write_bundle(d: Decision, players: pd.DataFrame, xp: pd.DataFrame, pipe, meta: dict) -> Path:
    ts = pd.Timestamp.now(tz="UTC").strftime("%Y%m%dT%H%M%SZ")
    root = REPORTS_DIR / meta["season"] / f"gw{d.gw:02d}" / ts
    b = root / "bundle"
    b.mkdir(parents=True, exist_ok=True)
    d.options.reset_index().to_parquet(b / "options.parquet")
    d.singles.to_parquet(b / "singles.parquet")
    d.hit_test.to_parquet(b / "hit_test.parquet")
    d.captain_table.reset_index().to_parquet(b / "captain.parquet")
    d.gk_table.reset_index().to_parquet(b / "gk.parquet")
    d.chip_table.reset_index().to_parquet(b / "chips.parquet")
    players.reset_index().rename(columns={"index": "Code"}).to_parquet(b / "players.parquet")
    xp.columns = [str(c) for c in xp.columns]
    xp.reset_index().to_parquet(b / "xp.parquet")
    proj = pipe.projection
    comp = proj.rows[[c for c in proj.rows.columns if c.startswith("c_")] +
                     ["code", "fixture", "gw", "tm", "opp", "home", "lam_for", "lam_against", "p_start", "p_sub",
                      "avail", "mins", "xp"]]
    comp.to_parquet(b / "projection_rows.parquet")
    pipe.team_form.reset_index().to_parquet(b / "team_form.parquet")
    if len(proj.pairs):
        proj.pairs.to_parquet(b / "lambda_pairs.parquet")
    if backtest.DECISIONS_PATH.exists():
        backtest.regret_summary(pd.read_parquet(backtest.DECISIONS_PATH)).reset_index().to_parquet(b / "regret.parquet")
    decision = {"gw": d.gw, "horizon": d.horizon, "choice": asdict(d.choice), "squad": d.squad, "xi": d.xi,
                "bench": d.bench, "captain": d.captain, "vice": d.vice, "gk_start": d.gk_start,
                "chips": d.chips, "bank_after": d.bank_after}
    (b / "decision.json").write_text(json.dumps(decision, indent=2, default=int))
    (b / "meta.json").write_text(json.dumps(meta, indent=2, default=str))
    return root


def render_report(root: Path) -> Path | None:
    """Executed notebook from the template, reading only the bundle. None if nbconvert isn't installed."""
    try:  # optional: the `report` extra (uv sync --extra report)
        import nbformat
        from nbconvert.preprocessors import ExecutePreprocessor
    except ImportError:
        return None
    src = TEMPLATE.read_text().replace("BUNDLE = None", f"BUNDLE = {str(root / 'bundle')!r}")
    nb = nbformat.v4.new_notebook()
    for block in src.split("# %%")[1:]:
        head, _, body = block.partition("\n")
        if head.strip() == "[markdown]":
            nb.cells.append(nbformat.v4.new_markdown_cell(
                "\n".join(line[2:] if line.startswith("# ") else line.lstrip("#") for line in body.strip().splitlines())))
        else:
            nb.cells.append(nbformat.v4.new_code_cell(body.strip()))
    ExecutePreprocessor(timeout=300, kernel_name="python3").preprocess(nb, {"metadata": {"path": str(root)}})
    out = root / f"advise_gw{json.loads((root / 'bundle' / 'decision.json').read_text())['gw']:02d}.ipynb"
    nbformat.write(nb, out)
    return out


def _git_sha() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO_DIR, capture_output=True,
                              text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def run(entry: int | None = None, horizon: int = 6, sims: int = 10_000, seed: int | None = None,
        report: bool = True, free_transfers: int | None = None, bank: float | None = None) -> AdviseResult:
    entry_id = team_mod.resolve_entry(entry)
    boot, fixtures_raw = api.fetch_bootstrap(), api.fetch_fixtures()
    my = team_mod.load_my_team(entry_id, boot)
    if entry:
        team_mod.remember_entry(entry_id)
    pipe = build_pipeline(refresh=True, boot=boot, fixtures_raw=fixtures_raw, engine="v2")
    gw = pipe.inputs.next_gw
    prices = player_prices(True, boot)
    players, xp = squad_frame(pipe.ppts, prices, gw, LAST_GW)
    players["own"] = pipe.inputs.players["own"].reindex(players.index).fillna(0.0)
    notes = list(pipe.inputs.notes)
    players, xp = _owned_frame(my, players, xp, notes)
    rows = pipe.projection.rows
    avail_next = rows[rows["gw"] == gw].groupby("code")["avail"].min()
    seed = seed if seed is not None else gw * 1000 + 13
    ft = my.free_transfers if free_transfers is None else free_transfers
    bk = my.bank if bank is None else bank
    var = variance_model()
    rules = DecisionRules(horizon=horizon, sims=sims)
    d = decide(list(my.codes), my.selling_prices, bk, ft, gw, players, xp, var, avail_next,
               my.chips_available, rules, seed=seed)
    reasons = _reasons(pipe, prices, my, d, players)
    deadline = next(e["deadline_time"] for e in boot["events"] if e["id"] == gw)
    text = format_decision(d, players, my, deadline, reasons, notes, ft)
    root = out = None
    meta = {"season": pipe.inputs.season, "gw": gw, "entry": entry_id, "deadline": deadline,
            "generated": pd.Timestamp.now(tz="UTC").isoformat(), "git": _git_sha(), "seed": seed,
            "sims": sims, "free_transfers": ft, "bank": bk, "params": asdict(pipe.projection.params),
            "rules": asdict(rules), "blend": pipe.projection.blend, "variance": var.by_pos,
            "variance_source": var.source, "dataset_last_gw": int(pipe.inputs.hist["gameweek"].max()),
            "odds_fixtures_next_gw": int(rows.loc[(rows["gw"] == gw) & rows["lam_mkt_for"].notna(), "fixture"].nunique())
            if "lam_mkt_for" in rows else 0, "notes": notes}
    if report:
        root = write_bundle(d, players, xp.copy(), pipe, meta)
        out = render_report(root)
    return AdviseResult(d, root, out, reasons, text)
