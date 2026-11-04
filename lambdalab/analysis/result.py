"""Result of one analysis: verdict report, chart scene builder, band check, readouts."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

from .. import scene as sc
from ..core import elements as el, templates as T


@dataclass
class Analysis:
    report: Optional[T.Report]
    build_scene: Callable[[float], sc.Scene]
    budget: Optional[el.Budget] = None
    two: Optional[el.TwoStateSummary] = None
    band: Optional[object] = None            # lambdalab.band.BandResult
    summary: str = ""
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    plotted: str = "output response"
    readouts: Dict[str, float] = field(default_factory=dict)
    device: Optional[dict] = None            # measured device readings
