"""
Vertebra data models for auto pedicle screw placement.

Provides dataclasses representing individual vertebrae extracted from
TotalSegmentator segmentation masks and the results of pedicle
morphology analysis.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


@dataclass
class Vertebra:
    """Single vertebra extracted from a segmentation mask.

    Attributes:
        label: TotalSegmentator label id (25=sacrum .. 43=T1).
        name: Human-readable name, e.g. "L1", "T12", "sacrum".
        centroid_lps: Centroid in LPS world coordinates, shape (3,).
        bounding_box: (min_corner, max_corner) in LPS world coordinates.
        volume_mm3: Physical volume in cubic millimetres.
        mask_indices: (N, 3) array of *ijk* voxel indices belonging to
            this vertebra.
    """

    label: int
    name: str
    centroid_lps: np.ndarray
    bounding_box: Tuple[np.ndarray, np.ndarray]
    volume_mm3: float
    mask_indices: np.ndarray

    def __post_init__(self) -> None:
        self.centroid_lps = np.asarray(self.centroid_lps, dtype=np.float64)
        if self.centroid_lps.shape != (3,):
            raise ValueError(
                f"centroid_lps must have shape (3,), got {self.centroid_lps.shape}"
            )

        bb_min = np.asarray(self.bounding_box[0], dtype=np.float64)
        bb_max = np.asarray(self.bounding_box[1], dtype=np.float64)
        if bb_min.shape != (3,) or bb_max.shape != (3,):
            raise ValueError("bounding_box corners must each have shape (3,)")
        self.bounding_box = (bb_min, bb_max)

        self.mask_indices = np.asarray(self.mask_indices)
        if self.mask_indices.ndim != 2 or self.mask_indices.shape[1] != 3:
            raise ValueError(
                f"mask_indices must have shape (N, 3), got {self.mask_indices.shape}"
            )


@dataclass
class PedicleAnalysisResult:
    """Result of pedicle morphology analysis for one vertebra.

    All spatial quantities are expressed in the **LPS** coordinate system
    to stay consistent with SimpleITK / DICOM conventions used
    throughout the application.
    """

    vertebra: Vertebra

    # Pedicle isthmus centres (LPS world coordinates)
    left_pedicle_center: Optional[np.ndarray] = None
    right_pedicle_center: Optional[np.ndarray] = None

    # Pedicle axis unit vectors (LPS)
    left_pedicle_axis: Optional[np.ndarray] = None
    right_pedicle_axis: Optional[np.ndarray] = None

    # Minimum transverse pedicle width (mm)
    left_pedicle_width: float = 0.0
    right_pedicle_width: float = 0.0

    # The smaller of the two width estimates (bounding-box extent of the
    # isthmus neighbourhood vs. inscribed diameter of the isthmus slice). This
    # is the conservative floor a reviewer
    # can compare it against.  On the axial-fallback path it equals the width:
    # that path produces only one estimate, so there is no smaller one.
    left_width_lower_bound_mm: float = 0.0
    right_width_lower_bound_mm: float = 0.0

    # Sides whose measured width failed their level's plausibility band, keyed
    # by side.  The only value is ``"implausible"``; a believable width leaves
    # no entry, so ``width_flags.get(side)`` is the whole check.  The planner
    # treats a flagged side as narrow -- wider entry search, level marked -- and
    # warns that the width itself could not be trusted.
    width_flags: Dict[str, str] = field(default_factory=dict)

    # Pedicle craniocaudal height at the isthmus (mm)
    left_pedicle_height: float = 0.0
    right_pedicle_height: float = 0.0

    # Inferior-medial corner of the isthmus cross-section (LPS world
    # coordinates): the most inferior voxel of the isthmus slice, taking the
    # one nearest the midline where several tie.  This is the landmark a
    # cortical bone trajectory starts from (see :mod:`src.core.cbt_planner`).
    # ``None`` when the pedicle came from the axial fallback, which never
    # isolates a single isthmus slice.
    left_pedicle_inferior_medial_lps: Optional[np.ndarray] = None
    right_pedicle_inferior_medial_lps: Optional[np.ndarray] = None

    # Which detection path produced the pedicle data ("subregion_label",
    # "subregion_label+coronal_isthmus", "coronal_isthmus" or
    # "axial_components"; empty when none succeeded).
    method: str = ""

    # Anterior vertebral body centre (LPS)
    vertebral_body_center: Optional[np.ndarray] = None

    # Superior vertebral-body endplate plane normal (LPS, +Z oriented)
    upper_endplate_normal: Optional[np.ndarray] = None

    # RMS residual of that plane fit over its retained inliers (mm), or None
    # when no plane was fitted.  A rough fit means the endplate direction the
    # planner aims along is a guess, so the number travels with the normal
    # instead of leaving the planner to trust it blindly.
    endplate_fit_rmse_mm: Optional[float] = None

    # Which reference the planner should aim and measure this level's screws
    # against: "own" (its own fit), "neighbours" (borrowed, see
    # endplate_reference_levels) or "none" (no usable reference at all).  ""
    # means unresolved -- :func:`~src.core.pedicle_analyzer.resolve_endplate_references`
    # has not run over this analysis, so callers fall back to today's
    # behaviour (see :func:`aiming_endplate_normal`).
    endplate_reference: str = ""

    # The normal a screw is actually aimed and measured against once resolved:
    # a copy of upper_endplate_normal when endplate_reference == "own", an
    # inverse-distance-weighted blend of trusted neighbours when
    # "neighbours", and None when "none".  Left None while unresolved.
    reference_endplate_normal: Optional[np.ndarray] = None

    # Donor level names (cranial to caudal) behind reference_endplate_normal
    # when endplate_reference == "neighbours"; empty otherwise.
    endplate_reference_levels: Tuple[str, ...] = ()

    # Overall analysis status
    success: bool = False

    # Previous width estimate, used only to re-check a failed planning threshold.
    legacy_pedicle_widths: Dict[str, float] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)
    # Earlier L5 coronal measurements for a traditional planning retry.
    earlier_l5_coronal: Optional[PedicleAnalysisResult] = None


def aiming_endplate_normal(analysis: Any) -> Optional[np.ndarray]:
    """The endplate normal a screw should be aimed and measured against.

    Duck-typed with ``getattr`` so the optimiser's unit tests and
    :class:`~src.tools.screw_tool.ScrewTool`'s hand-built registry stand-ins
    (which model only ``upper_endplate_normal``) keep behaving exactly as
    before: when ``endplate_reference`` is empty (unresolved --
    :func:`~src.core.pedicle_analyzer.resolve_endplate_references` never ran,
    or the stand-in does not model the field at all), this returns the level's
    own ``upper_endplate_normal``.  Once resolved, it returns
    ``reference_endplate_normal`` instead -- the level's own fit, a
    neighbour-borrowed blend, or ``None``, per ``endplate_reference``.
    """
    if not getattr(analysis, "endplate_reference", ""):
        return getattr(analysis, "upper_endplate_normal", None)
    return getattr(analysis, "reference_endplate_normal", None)
