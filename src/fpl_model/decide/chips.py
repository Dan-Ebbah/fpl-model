"""When to play the remaining chips before they expire.

Each half-season's chips expire at its last gameweek (GW19, GW38), and only one
chip can be played per gameweek. Far from that deadline, waiting has real value
(blank and double gameweeks get announced late, and the projection doesn't know
about them), so `decide` plays a chip only in its clear peak week. Close to the
deadline that rule wastes chips: with three chips and five weeks left, "hold
until the peak" can't hold all three, and a chip unplayed at the deadline is
worth nothing.

So once the weeks left are few (`len(window) <= n_chips + slack`) the chips
are scheduled jointly: each chip gets its own week to maximise the total chip
value over the window. Schedules within `tie` xP of the best are a tie, broken
by playing sooner. Later weeks' values assume today's squad and today's
availability news, so they're worth less than their face value, and a chip
left for the final week has no fallback if that week goes wrong.
"""

from __future__ import annotations

from itertools import permutations

import pandas as pd

UNPLAYED = 10_000  # sort key for a chip left unplayed: worse than any real week


def under_pressure(n_weeks: int, n_chips: int, slack: int) -> bool:
    """True when the window is short enough that the chips must be scheduled jointly."""
    return n_chips > 0 and n_weeks <= n_chips + slack


def schedule(values: pd.DataFrame, tie: float) -> dict[str, int | None]:
    """{chip: gameweek or None}: one chip per gameweek, maximising total value.

    values: index gameweeks of the window, one column per chip still available,
    each cell the chip's xP gain in that week. A chip is left unplayed (None)
    only when there are fewer weeks than chips or when every week it could take
    is worth less than nothing. Schedules within `tie` of the best total are a
    tie, broken by playing chips sooner.
    """
    chips = list(values.columns)
    weeks = [int(g) for g in values.index]
    if not chips:
        return {}
    slots: list[int | None] = weeks + [None] * len(chips)
    seen, cands = set(), []
    for combo in permutations(slots, len(chips)):
        if combo in seen:
            continue
        seen.add(combo)
        total = sum(float(values.at[g, c]) for c, g in zip(chips, combo) if g is not None)
        cands.append((total, combo))
    best = max(t for t, _ in cands)
    close = [(t, c) for t, c in cands if t >= best - tie - 1e-9]
    _, plan = min(close, key=lambda tc: (sorted(UNPLAYED if g is None else g for g in tc[1]), -tc[0]))
    return dict(zip(chips, plan))
