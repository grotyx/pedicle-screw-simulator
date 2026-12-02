"""Classification of where a screw leaves the pedicle, and of facet violation.

Two complementary descriptions of a malpositioned screw:

* **Heary direction** — the anatomical direction of the worst cortical breach
  (Heary 2004), derived from the offset between the breaching sample and the
  centreline point it belongs to. A medial breach threatens the canal, a
  lateral one the segmental vessels, an inferior one the exiting root.
* **Facet violation grade** — a Babu (2012) 0-3 approximation measured from the
  proximal (head) end of the screw to the cephalad vertebra's segmentation.
  Violating the facet above the instrumented level is a known driver of
  adjacent-segment degeneration.

Both work in LPS millimetres (+X left, +Y posterior, +Z superior), the
convention every geometry module in this app uses.
"""

from __future__ import annotations

from typing import Sequence, Tuple

import numpy as np

from ..utils.constants import FACET_CONTACT_DISTANCE_MM
from .screw_grading import MAX_BATCH_SAMPLE_POINTS, ScrewGrader

Point3 = Sequence[float]

#: Fraction of the screw, measured from the entry point, that can reach the
#: facet joint above the instrumented level.
PROXIMAL_FRACTION = 0.3

#: Penetration at or beyond this depth counts as a frank facet violation.
FACET_PENETRATION_MM = 1.0

#: Prefix of the note a medial breach raises.  It is regenerated on every
#: re-grade (see :data:`src.tools.screw_tool._DERIVED_WARNING_PREFIXES`), so the
#: planner and the manual tool must build it from this one function or an edited
#: screw will lose -- or keep -- a canal warning its trajectory disproves.
MEDIAL_BREACH_WARNING_PREFIX = "Medial breach"


def medial_breach_warning(medial_breach_mm: float) -> str:
    """The note a screw that left the pedicle toward the canal carries."""
    return f"{MEDIAL_BREACH_WARNING_PREFIX} {float(medial_breach_mm):.1f} mm — canal side"


_NO_CEPHALAD = (0, "no cephalad vertebra segmented")


def heary_direction(breach_point_lps: Point3, centreline_point_lps: Point3, side: str) -> str:
    """Anatomical direction of a breach, as ``breach_point`` seen from the centreline.

    Returns ``"medial"``, ``"lateral"``, ``"anterior"``, ``"posterior"``,
    ``"superior"``, ``"inferior"`` or ``"none"`` (coincident points). The
    dominant axis of the offset decides; on the x axis the sign is read with
    ``side`` (``"left"`` or ``"right"``), since LPS +X points to the patient's
    left and medial is therefore -X on the left and +X on the right.
    """
    d = np.asarray(breach_point_lps, dtype=np.float64) - np.asarray(centreline_point_lps, dtype=np.float64)
    if not np.any(np.abs(d) > 1e-9):
        return "none"
    axis = int(np.argmax(np.abs(d)))
    if axis == 0:
        medial = d[0] < 0 if str(side).lower() == "left" else d[0] > 0
        return "medial" if medial else "lateral"
    if axis == 1:
        return "anterior" if d[1] < 0 else "posterior"
    return "superior" if d[2] > 0 else "inferior"


def facet_violation_grade(
    grader: ScrewGrader,
    entry: Point3,
    target: Point3,
    diameter_mm: float,
    label: int,
) -> Tuple[int, str]:
    """Babu-style facet violation grade (0-3) with its description.

    The cephalad vertebra is ``label + 1`` in TotalSegmentator's ``total``
    numbering (L4 = 28 -> L3 = 29). Only the proximal 30 % of the screw is
    considered: the shaft and tip lie inside the vertebral body and cannot
    reach the joint. The grades are

    * 0 — the screw stays more than ``FACET_CONTACT_DISTANCE_MM`` away,
    * 1 — it comes within that distance without entering the cephalad label,
    * 2 — it enters it by less than ``FACET_PENETRATION_MM``,
    * 3 — it penetrates it by at least that much.

    Grade 0 is also reported when the cephalad vertebra is missing (the top of
    the labelled range, or simply not segmented), with a distinguishing text.
    """
    from .pedicle_analyzer import VERTEBRA_LABELS  # local import: avoids a cycle

    cephalad = int(label) + 1
    if cephalad not in VERTEBRA_LABELS or not grader.has_label(cephalad):
        return _NO_CEPHALAD

    grade = int(facet_violation_grades_batch(grader, entry, target, diameter_mm, label)[0])
    descriptions = (
        "no facet contact",
        "screw abuts the cephalad facet",
        "screw enters the cephalad facet (<1 mm)",
        "screw penetrates the cephalad facet",
    )
    return grade, descriptions[grade]


def facet_violation_grades_batch(
    grader: ScrewGrader,
    entries: np.ndarray,
    targets: np.ndarray,
    diameter_mm: float,
    label: int,
) -> np.ndarray:
    """Grade seated screws with the same sampler used for a single screw."""
    from .pedicle_analyzer import VERTEBRA_LABELS

    starts = np.asarray(entries, dtype=np.float64).reshape(-1, 3)
    ends = np.asarray(targets, dtype=np.float64).reshape(-1, 3)
    if starts.shape != ends.shape:
        raise ValueError("entries and targets must have the same shape")
    grades = np.zeros(len(starts), dtype=np.int8)
    cephalad = int(label) + 1
    if not len(starts) or cephalad not in VERTEBRA_LABELS or not grader.has_label(cephalad):
        return grades

    finite = np.isfinite(starts).all(axis=1) & np.isfinite(ends).all(axis=1)
    if not finite.any() or not np.isfinite(diameter_mm):
        return grades
    starts, ends = starts[finite], ends[finite]
    deltas = ends - starts
    lengths = np.linalg.norm(deltas, axis=1)
    valid_rows = np.flatnonzero(finite)
    # The scalar cylinder has its own rounded station count per screw. A
    # common spacing based on the longest screw would change the facet grade.
    steps = np.maximum(1, np.rint(lengths / grader._step).astype(int))
    stations = np.arange(int(np.ceil(PROXIMAL_FRACTION * steps.max())) + 1)
    directions = np.zeros_like(deltas)
    moving = lengths > 1e-12
    directions[moving] = deltas[moving] / lengths[moving, None]
    offsets = grader._batch_radial_offsets(directions, float(diameter_mm) / 2)
    offsets = np.concatenate((np.zeros((len(starts), 1, 3)), offsets), axis=1)
    chunk = max(1, MAX_BATCH_SAMPLE_POINTS // (len(stations) * offsets.shape[1]))
    for lo in range(0, len(starts), chunk):
        rows = slice(lo, lo + chunk)
        fractions = stations[None, :] / steps[rows, None]
        centres = starts[rows, None, :] + deltas[rows, None, :] * fractions[..., None]
        points = centres[:, :, None, :] + offsets[rows, None, :, :]
        proximal = (np.linalg.norm(points - starts[rows, None, None, :], axis=-1)
                    <= PROXIMAL_FRACTION * lengths[rows, None, None] + 1e-9)
        proximal &= fractions[..., None] <= 1.0
        d_out, d_in = grader.distances_at_points(points[proximal], cephalad)
        entered = d_out == 0.0
        sample_grades = np.where(
            entered, np.where(d_in >= FACET_PENETRATION_MM, 3, 2),
            d_out <= FACET_CONTACT_DISTANCE_MM,
        )
        block = np.zeros(proximal.shape, dtype=np.int8)
        block[proximal] = sample_grades
        grades[valid_rows[rows]] = block.max(axis=(1, 2))
    return grades
