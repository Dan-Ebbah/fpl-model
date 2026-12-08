"""Minutes: P(start) and P(sub appearance) from each player's recent record.

Two L2-penalised logistic regressions, fitted on every earlier player-match
of the season. Features come from the player's *previous* rows only, so a
row's own outcome never leaks into its prediction.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

FEATS = ["f_s1", "f_s3", "f_s6", "f_m3", "f_sall", "f_n"]


def selection_history(h: pd.DataFrame) -> pd.DataFrame:
    """The rows that say something about selection: drops matches the player
    missed while flagged out (`availability.mark_unavailable`).

    Without this a player back from a month out has f_s3 = 0, reads as dropped,
    and the training set learns "no recent starts -> no start" from injury
    spells, which drags every mid-range P(start) down. Current flags are
    applied separately, per fixture, by `availability.availability`.
    """
    if "unavailable" not in h:
        return h
    return h[~h["unavailable"].astype(bool)]


def minute_feats(h: pd.DataFrame) -> pd.DataFrame:
    """Per row, from that player's earlier rows: last start, start rate over the
    last 3 / 6 / all matches, minutes share over the last 3, log match count.

    `h` must be sorted by (code, kickoff_time).
    """
    h = h.copy()
    key = h["code"]
    s = h["starts"].clip(0, 1).astype(float)
    m = (h["minutes"] / 90).astype(float)
    s_prev, m_prev = s.groupby(key).shift(1), m.groupby(key).shift(1)

    def roll(x: pd.Series, n: int) -> pd.Series:
        return x.groupby(key).rolling(n, min_periods=1).mean().reset_index(level=0, drop=True)

    h["f_s1"] = h["starts"].groupby(key).shift(1)
    h["f_s3"], h["f_s6"], h["f_m3"] = roll(s_prev, 3), roll(s_prev, 6), roll(m_prev, 3)
    h["f_sall"] = s_prev.groupby(key).expanding().mean().reset_index(level=0, drop=True)
    h["f_n"] = np.log1p(h.groupby("code").cumcount())
    return h


def design(d: pd.DataFrame) -> np.ndarray:
    return np.c_[np.ones(len(d)), d[FEATS].fillna(0).values]


def logit_fit(X: np.ndarray, y: np.ndarray, l2: float = 1.0, iters: int = 30) -> np.ndarray:
    b = np.zeros(X.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-X @ b))
        H = X.T @ (X * (p * (1 - p))[:, None]) + l2 * np.eye(len(b))
        b += np.linalg.solve(H, X.T @ (y - p) - l2 * b)
    return b


@dataclass
class MinutesModel:
    b_start: np.ndarray
    b_sub: np.ndarray

    @classmethod
    def fit(cls, h: pd.DataFrame) -> MinutesModel:
        F = minute_feats(h)
        tr = F[F["f_s1"].notna()]
        b_start = logit_fit(design(tr), (tr["starts"] > 0).astype(float).values)
        bench = tr[tr["starts"] == 0]
        b_sub = logit_fit(design(bench), (bench["minutes"] > 0).astype(float).values)
        return cls(b_start, b_sub)

    def next_match(self, h: pd.DataFrame, codes: pd.Index) -> pd.DataFrame:
        """P(start), P(sub | not started) for each code's next match.

        A code with no rows gets all-zero features: the model's view of a
        player who has never started, which is what an unproven signing is.
        """
        now = int(h["gameweek"].max())
        phantom = h.groupby("code").tail(1).assign(gameweek=now + 1, starts=np.nan, minutes=np.nan,
                                                  kickoff_time="9999")
        F = minute_feats(pd.concat([h, phantom]).sort_values(["code", "kickoff_time"], kind="stable"))
        last = F[F["gameweek"] == now + 1].set_index("code").reindex(codes)
        X = design(last)
        return pd.DataFrame({"p_start": 1 / (1 + np.exp(-X @ self.b_start)),
                             "p_sub": 1 / (1 + np.exp(-X @ self.b_sub))}, index=codes)
