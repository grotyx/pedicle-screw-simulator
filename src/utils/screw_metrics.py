"""Reading the planner's pedicle-width verdict off a screw.

Three views show the same two numbers -- the plan table's Pedicle column, the
cockpit's Pedicle row and the colour of the screw in 3D and on the MPR planes --
and a screw's metric bundle is free-form, so every one of them would otherwise
grow its own "is this dict entry a truthy float" logic.  This module is Qt-free
and numpy-free on purpose: the table imports it, so does the controller, and so
could a report.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Mapping, Optional

#: Planner-owned metric keys.  Both survive a re-grade (they are absent from
#: :data:`src.tools.screw_tool._GRADER_MEASURED_METRIC_KEYS`), and both are
#: simply missing on a manually placed screw, which has no pedicle analysis
#: behind it -- "unknown", not "normal".
NARROW_PEDICLE_KEY = "narrow_pedicle"
PEDICLE_WIDTH_KEY = "pedicle_width_mm"

#: Set when the analyser's plausibility gate rejected the width (in either
#: direction).  The narrow *policy* still applies -- wider entry search, medial
#: wall guarded, marked for review -- but the number itself is not a finding
#: about the patient, so nothing may present it as one.
WIDTH_UNCERTAIN_KEY = "width_uncertain"

#: Shown wherever a width was never measured.
UNKNOWN_TEXT = "--"


def screw_metrics(screw: Any) -> Dict[str, Any]:
    """One screw's metric bundle as a plain dict (``{}`` when it has none)."""
    metrics = getattr(screw, "metrics", None)
    return dict(metrics) if isinstance(metrics, Mapping) else {}


def is_narrow_pedicle(metrics: Mapping[str, Any]) -> bool:
    """Whether the planner marked this screw's pedicle for review.

    True for a genuinely narrow pedicle *and* for one whose width the analyser
    rejected: both are planned under the same policy and both are drawn in the
    danger colour, because both mean "look at this level yourself".  Use
    :func:`is_width_uncertain` to tell the two apart in words.
    """
    return bool(metrics.get(NARROW_PEDICLE_KEY))


def is_width_uncertain(metrics: Mapping[str, Any]) -> bool:
    """Whether the analyser refused to stand behind this screw's width."""
    return bool(metrics.get(WIDTH_UNCERTAIN_KEY))


def pedicle_width_mm(metrics: Mapping[str, Any]) -> Optional[float]:
    """The measured pedicle width, or ``None`` when it was never measured."""
    value = metrics.get(PEDICLE_WIDTH_KEY)
    if value is None or isinstance(value, (bool, str)):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def pedicle_cell_text(metrics: Mapping[str, Any]) -> str:
    """The plan table's Pedicle cell: the width, flagged when it is not trusted.

    A rejected width keeps a trailing ``?`` so the column never presents a
    number the analyser disowned as if it were a measurement; the chip beside
    it already says the level needs review.
    """
    width = pedicle_width_mm(metrics)
    if width is None:
        return UNKNOWN_TEXT
    suffix = "?" if is_width_uncertain(metrics) else ""
    return f"{width:.1f} mm{suffix}"


def pedicle_row_text(metrics: Mapping[str, Any]) -> str:
    """The cockpit's Pedicle row, which has room to spell the verdict out."""
    text = pedicle_cell_text(metrics)
    if text == UNKNOWN_TEXT:
        return text
    if is_width_uncertain(metrics):
        # Checked first: an out-of-band width is flagged in *either* direction,
        # so "narrow" would be plain wrong for the wide half of those.
        return f"{text} · width not trusted"
    if is_narrow_pedicle(metrics):
        return f"{text} · narrow"
    return text


def _metric_float(metrics: Mapping[str, Any], key: str) -> Optional[float]:
    """A finite number stored under ``key``; ``None`` for anything else."""
    value = metrics.get(key)
    if value is None or isinstance(value, (bool, str)):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def surface_hu_text(metrics: Mapping[str, Any]) -> str:
    """Surface HU shares as ``"low / mid / high %"``, or ``--`` when unmeasured.

    The bins are :data:`src.core.screw_grading.SURFACE_HU_LOW` /
    ``SURFACE_HU_HIGH`` (<130, 130-249, >=250 HU); :func:`surface_hu_tooltip`
    spells them out next to the sample count.
    """
    shares = [
        _metric_float(metrics, key)
        for key in ("surface_hu_low_pct", "surface_hu_mid_pct", "surface_hu_high_pct")
    ]
    if any(share is None for share in shares):
        return UNKNOWN_TEXT
    coverage = _metric_float(metrics, "surface_hu_coverage_pct")
    partial = "*" if coverage is not None and coverage < 100.0 else ""
    return " / ".join(f"{share:.0f}" for share in shares) + " %" + partial


def surface_hu_tooltip(metrics: Mapping[str, Any]) -> str:
    """Which bin each share is, and how many CT samples they come from."""
    samples = _metric_float(metrics, "surface_hu_samples")
    count = f" from {samples:.0f} samples" if samples is not None else ""
    coverage = _metric_float(metrics, "surface_hu_coverage_pct")
    partial = (
        f" * Only {coverage:.0f}% of the surface lies inside the CT."
        if coverage is not None and coverage < 100.0
        else ""
    )
    return (
        "Share of CT samples at the screw surface below 130 / 130-249 / "
        f"250 HU and above{count}, past the 3 mm cortical entry zone. "
        f"Sampled CT numbers, not a tissue classification.{partial}"
    )
