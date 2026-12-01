"""Best legal XI and captain for a 15, and FPL's automatic substitutions."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

FORMATIONS = [(3, 4, 3), (3, 5, 2), (4, 3, 3), (4, 4, 2), (4, 5, 1), (5, 2, 3), (5, 3, 2), (5, 4, 1)]
POS_ORDER = ("GK", "DEF", "MID", "FWD")
MIN_IN_XI = {"GK": 1, "DEF": 3, "MID": 2, "FWD": 1}


def best_xi(squad: Sequence[int], value: Mapping[int, float], pos: Mapping[int, str]) -> tuple[list[int], int, float, float]:
    """(xi, captain, XI total including the captain's second score, bench total) maximising `value`.

    Ties keep the squad's order (stable sort), so the result is deterministic.
    """
    by = {p: sorted((c for c in squad if pos[c] == p), key=lambda c: -value[c]) for p in POS_ORDER}
    best: tuple[float, list[int]] | None = None
    for d, m, f in FORMATIONS:
        if len(by["DEF"]) < d or len(by["MID"]) < m or len(by["FWD"]) < f or not by["GK"]:
            continue
        xi = [by["GK"][0], *by["DEF"][:d], *by["MID"][:m], *by["FWD"][:f]]
        tot = sum(value[c] for c in xi)
        if best is None or tot > best[0] + 1e-12:
            best = (tot, xi)
    if best is None:
        raise ValueError("squad cannot field a legal XI")
    tot, xi = best
    cap = max(xi, key=lambda c: value[c])
    bench = sum(value[c] for c in squad) - tot
    return xi, cap, tot + value[cap], bench


def bench_order(squad: Sequence[int], xi: Sequence[int], value: Mapping[int, float], pos: Mapping[int, str]) -> list[int]:
    """Bench as FPL orders it: the reserve keeper first, then outfielders by `value`."""
    rest = [c for c in squad if c not in xi]
    gk = [c for c in rest if pos[c] == "GK"]
    return gk + sorted((c for c in rest if pos[c] != "GK"), key=lambda c: -value[c])


def auto_subs(xi: Sequence[int], bench: Sequence[int], played: Mapping[int, bool], pos: Mapping[int, str]) -> list[int]:
    """The XI after FPL's automatic substitutions.

    Each starter who didn't play is replaced by the first bench player (in
    order) who played and keeps the formation legal; the keeper is only
    replaced by the reserve keeper.
    """
    team = list(xi)
    used: set[int] = set()
    for s in [c for c in xi if not played.get(c, False)]:
        for b in bench:
            if b in used or not played.get(b, False):
                continue
            if (pos[s] == "GK") != (pos[b] == "GK"):
                continue
            trial = [b if c == s else c for c in team]
            counts = {p: sum(pos[c] == p for c in trial) for p in POS_ORDER}
            if all(counts[p] >= MIN_IN_XI[p] for p in POS_ORDER):
                team, _ = trial, used.add(b)
                break
    return team
