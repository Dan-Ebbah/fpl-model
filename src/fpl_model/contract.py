"""The `Pipeline` contract: what a projection engine hands to the CLI, web UI and explainer.

Kept in its own module so both engines (pipeline.py's legacy port and v2)
can build one without importing each other.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import pandas as pd

if TYPE_CHECKING:
    from .style import TeamStyle


@dataclass
class Pipeline:
    """Projections plus the intermediate tables the explainer reads."""

    ppts: pd.DataFrame
    model: pd.DataFrame
    team_form: pd.DataFrame | None = None  # None when the in-season layer is off
    style: TeamStyle | None = None  # legacy only: v2 has no style layer (it failed out of sample)
    boot: dict | None = None
    projection: object | None = None  # v2 only: the v2.project.Projection behind ppts
    inputs: object | None = None      # v2 only: the v2.engine.Inputs it was built from
