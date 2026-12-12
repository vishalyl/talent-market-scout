"""Per-run settings passed with `context=` (not part of the checkpointed state)."""
from __future__ import annotations

from dataclasses import dataclass

from scout import config


@dataclass
class ScoutContext:
    auto_approve_plan: bool = config.AUTO_APPROVE_PLAN_DEFAULT   # False -> pause for plan review
    output_root: str = "runs"                                   # where briefs are written
