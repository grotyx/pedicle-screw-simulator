"""
Pedicle morphology analyzer for vertebral segmentation masks.

Takes a TotalSegmentator multilabel mask (SimpleITK image) and produces
per-vertebra pedicle geometry: isthmus centre, axis direction, minimum
width, and vertebral body centre.  All output coordinates are in the
DICOM **LPS** coordinate system.
"""

from __future__ import annotations

import logging
import math
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np
import SimpleITK as sitk
from scipy import ndimage as ndi

from .vertebra import PedicleAnalysisResult, Vertebra

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# TotalSegmentator vertebrae label map (task="total", v2)
# ---------------------------------------------------------------------------
VERTEBRA_LABELS: Dict[int, str] = {
    25: "sacrum",
    26: "S1",
    27: "L5",
    28: "L4",
    29: "L3",
    30: "L2",
    31: "L1",
    32: "T12",
    33: "T11",
    34: "T10",
    35: "T9",
    36: "T8",
    37: "T7",
    38: "T6",
    39: "T5",
    40: "T4",
    41: "T3",
    42: "T2",
    43: "T1",
}

#: Endplate plane-fit RMS residual above which the fit is called rough (mm).
#: One millimetre is a single lumbar CT voxel; 1.5 mm is the point at which the
#: fitted plane can no longer be told apart from the stair steps of the mask it
#: was fitted to, and the endplate-parallel trajectory built on it deserves a
#: second look in the sagittal view.
ENDPLATE_FIT_RMSE_WARNING_MM: float = 1.5


def endplate_fit_warning(rmse_mm: float) -> str:
    """The single wording for a rough upper-endplate fit.

    Both the analyser and :mod:`src.core.auto_screw_planner` emit this text --
    the analyser onto the analysis, the planner onto the screw that used it --
    so it lives in one place and cannot drift between them.
    """
    return (
        f"Upper endplate fit is rough (RMSE {rmse_mm:.1f} mm) — "
        "check the sagittal view"
    )


#: Endplate fit RMSE above which a level's *own* fit is untrusted for aiming
#: (mm), rather than merely rough.  Every well-fitted level in the reported
#: study came in at 1.88 mm or better (S1 1.88, L3 1.87, L5 1.49); every
#: untrustworthy one started at 5.22 mm (L1) and climbed to 6.82 mm (L2).  3.0
#: sits about 1.6x above the worst trusted fit and 1.7x below the best
#: untrusted one (their geometric midpoint is about 3.1), and it is two to
#: three lumbar CT slices deep -- far beyond the stair-step noise
#: ``ENDPLATE_FIT_RMSE_WARNING_MM`` is about, and about the depth of a real
#: superior-surface irregularity (a compression fracture or a Schmorl node).
#: Between 1.5 and 3.0 mm the own fit is still used, with today's rough-fit
#: warning; only past 3.0 mm does the planner stop trusting it to aim with.
ENDPLATE_FIT_UNTRUSTED_RMSE_MM: float = 3.0

#: How many levels up or down :func:`resolve_endplate_references` may search
#: for a trusted donor.  Beyond two levels the segmental lordosis differs too
#: much for a borrowed normal to be a better aim than a horizontal fallback.
ENDPLATE_REFERENCE_MAX_LEVEL_GAP: int = 2

#: Values :attr:`~src.core.vertebra.PedicleAnalysisResult.endplate_reference`
#: may hold.
ENDPLATE_REFERENCE_OWN = "own"
ENDPLATE_REFERENCE_NEIGHBOURS = "neighbours"
ENDPLATE_REFERENCE_NONE = "none"

#: Sacrum and S1 never donate or borrow an endplate reference.  The
#: lumbosacral angle differs from L5's own by 15-30 degrees, so borrowing
#: across it would be worse than a rough own fit, and giving S1's normal to
#: L5 (or the reverse) would tilt the receiving level badly.
_ENDPLATE_REFERENCE_EXCLUDED_LABELS = frozenset({25, 26})

#: Shared prefix of every endplate-reference warning, so a caller can spot one
#: without matching the whole sentence.
ENDPLATE_REFERENCE_WARNING_PREFIX = "Endplate reference"


def endplate_neighbour_reference_warning(
    rmse_mm: Optional[float], levels: Sequence[str]
) -> str:
    """Wording for a level aimed along a well-fitted neighbour instead of its own.

    ``rmse_mm`` is ``None`` when the level had no own fit to be rough about at
    all (a missing plane, not a bad one); the wording says which case applies.
    """
    joined = " and ".join(levels)
    if rmse_mm is None:
        return (
            f"{ENDPLATE_REFERENCE_WARNING_PREFIX}: no upper-endplate fit; "
            f"aimed along {joined} — check the sagittal view"
        )
    return (
        f"{ENDPLATE_REFERENCE_WARNING_PREFIX}: own upper-endplate fit too "
        f"rough (RMSE {rmse_mm:.1f} mm); aimed along {joined} — check the "
        "sagittal view"
    )


#: How a level with no endplate reference is aimed, per planning back-end: the
#: legacy planner keeps the target at the entry height, while the optimiser
#: sweeps the sagittal angle around the pedicle axis and lets its other
#: objectives choose.
NO_REFERENCE_AIM_LEGACY = "used horizontal sagittal trajectory"
NO_REFERENCE_AIM_OPTIMIZER = "sagittal angle searched around the pedicle axis"


def endplate_no_reference_warning(
    rmse_mm: float, aim: str = NO_REFERENCE_AIM_LEGACY
) -> str:
    """Wording for a rough fit with no well-fitted neighbour to borrow from.

    ``aim`` says what the back-end did instead: :data:`NO_REFERENCE_AIM_LEGACY`
    or :data:`NO_REFERENCE_AIM_OPTIMIZER`.
    """
    return (
        f"{ENDPLATE_REFERENCE_WARNING_PREFIX}: own upper-endplate fit too "
        f"rough (RMSE {rmse_mm:.1f} mm) and no well-fitted neighbour; {aim}"
    )


def resolve_endplate_references(analyses: Sequence[PedicleAnalysisResult]) -> None:
    """Decide, per analysis, what its screw should be aimed and measured against.

    Idempotent, and safe to call over overlapping sets: a lone re-resolved
    analysis first (see ``AutoScrewPlanner._plan_screw``), then the whole batch
    including context levels (see ``AutoScrewPlanner.plan_all``).  Mutates
    only ``endplate_reference``, ``reference_endplate_normal`` and
    ``endplate_reference_levels`` -- never ``upper_endplate_normal`` or
    ``endplate_fit_rmse_mm``, so the raw measurement always survives for
    diagnostics regardless of which reference was chosen.

    A level is *trusted* when it has its own normal, is not sacrum/S1, and its
    fit RMSE is either unrecorded (``None`` -- every hand-built test analysis
    looks like this, and must keep planning exactly as it does today) or at
    most :data:`ENDPLATE_FIT_UNTRUSTED_RMSE_MM`.

    * Sacrum/S1: reference is its own fit when it has one, else none -- it
      never borrows and is never offered as a donor.
    * A trusted level: reference is its own fit.
    * Otherwise (a rough fit, or none at all): reference is the
      inverse-distance-weighted average of the nearest trusted donor above and
      the nearest trusted donor below (within
      :data:`ENDPLATE_REFERENCE_MAX_LEVEL_GAP` levels; a higher
      TotalSegmentator label is more cranial), oriented ``+Z``.  With one donor
      this is just that donor's normal; with two adjacent donors it is a plain
      average.  With no donor within reach, the reference is none.
    """
    by_label: Dict[int, PedicleAnalysisResult] = {
        a.vertebra.label: a for a in analyses
    }

    def is_trusted(a: PedicleAnalysisResult) -> bool:
        if a.vertebra.label in _ENDPLATE_REFERENCE_EXCLUDED_LABELS:
            return False
        if a.upper_endplate_normal is None:
            return False
        rmse = a.endplate_fit_rmse_mm
        return rmse is None or rmse <= ENDPLATE_FIT_UNTRUSTED_RMSE_MM

    for analysis in analyses:
        label = analysis.vertebra.label

        if label in _ENDPLATE_REFERENCE_EXCLUDED_LABELS:
            if analysis.upper_endplate_normal is not None:
                analysis.endplate_reference = ENDPLATE_REFERENCE_OWN
                analysis.reference_endplate_normal = np.array(
                    analysis.upper_endplate_normal, dtype=np.float64
                )
            else:
                analysis.endplate_reference = ENDPLATE_REFERENCE_NONE
                analysis.reference_endplate_normal = None
            analysis.endplate_reference_levels = ()
            continue

        if is_trusted(analysis):
            analysis.endplate_reference = ENDPLATE_REFERENCE_OWN
            analysis.reference_endplate_normal = np.array(
                analysis.upper_endplate_normal, dtype=np.float64
            )
            analysis.endplate_reference_levels = ()
            continue

        # Rough or missing own fit: find the nearest trusted donor above and
        # below, each within ENDPLATE_REFERENCE_MAX_LEVEL_GAP levels.
        above: Optional[PedicleAnalysisResult] = None
        above_distance = 0
        for distance in range(1, ENDPLATE_REFERENCE_MAX_LEVEL_GAP + 1):
            candidate = by_label.get(label + distance)
            if candidate is not None and is_trusted(candidate):
                above, above_distance = candidate, distance
                break
        below: Optional[PedicleAnalysisResult] = None
        below_distance = 0
        for distance in range(1, ENDPLATE_REFERENCE_MAX_LEVEL_GAP + 1):
            candidate = by_label.get(label - distance)
            if candidate is not None and is_trusted(candidate):
                below, below_distance = candidate, distance
                break

        donors: List[Tuple[PedicleAnalysisResult, int]] = []
        if above is not None:
            donors.append((above, above_distance))
        if below is not None:
            donors.append((below, below_distance))

        if not donors:
            analysis.endplate_reference = ENDPLATE_REFERENCE_NONE
            analysis.reference_endplate_normal = None
            analysis.endplate_reference_levels = ()
            continue

        weighted = np.zeros(3, dtype=np.float64)
        for donor, distance in donors:
            donor_normal = np.asarray(donor.upper_endplate_normal, dtype=np.float64)
            donor_norm = float(np.linalg.norm(donor_normal))
            if donor_norm <= 1e-9:
                continue
            weighted += (donor_normal / donor_norm) / float(distance)
        norm = float(np.linalg.norm(weighted))
        if norm <= 1e-9:
            analysis.endplate_reference = ENDPLATE_REFERENCE_NONE
            analysis.reference_endplate_normal = None
            analysis.endplate_reference_levels = ()
            continue

        reference = weighted / norm
        if reference[2] < 0.0:
            reference = -reference
        analysis.endplate_reference = ENDPLATE_REFERENCE_NEIGHBOURS
        analysis.reference_endplate_normal = reference
        # Cranial to caudal: the above donor (if any) first, then below.
        levels: List[str] = []
        if above is not None:
            levels.append(above.vertebra.name)
        if below is not None:
            levels.append(below.vertebra.name)
        analysis.endplate_reference_levels = tuple(levels)


def endplate_context_labels(
    selected: Sequence[int], available: Iterable[int]
) -> List[int]:
    """Labels near ``selected`` worth analysing as endplate context only.

    A level the surgeon did not select for planning may still hold the
    well-fitted normal a selected rough level needs to borrow.  Returns every
    ``available`` label that is not itself selected, is not excluded from
    donating (sacrum/S1), and lies within
    :data:`ENDPLATE_REFERENCE_MAX_LEVEL_GAP` levels of some selected label.
    """
    selected_set = {int(s) for s in selected}
    context: List[int] = []
    for raw_label in available:
        label = int(raw_label)
        if label in selected_set or label in _ENDPLATE_REFERENCE_EXCLUDED_LABELS:
            continue
        if any(
            abs(label - s) <= ENDPLATE_REFERENCE_MAX_LEVEL_GAP for s in selected_set
        ):
            context.append(label)
    return sorted(context)


#: Lateral offset from the vertebral body below which the axial re-check stops
#: using the sign of the offset to tell left from right.  At a smaller offset
#: the recorded centre sits on the body's own column and the sign is noise.
_AXIAL_RECHECK_SIDE_MARGIN_MM: float = 2.0


# Labels for which pedicle analysis is not meaningful.
_SKIP_PEDICLE_LABELS: frozenset = frozenset({25})  # sacrum


class PedicleAnalyzer:
    """Analyze vertebral pedicle morphology from segmentation masks.

    Parameters
    ----------
    mask_image : sitk.Image
        TotalSegmentator multilabel mask.  Voxel values correspond to
        label ids defined in ``VERTEBRA_LABELS``.
    ct_image : sitk.Image, optional
        Original CT volume for Hounsfield-unit sampling.  Not used in
        the current implementation but reserved for future density-aware
        analysis.
    pedicle_mask : ndarray, optional
        Boolean ``(z, y, x)`` pedicle subregion label on the *same grid*
        as ``mask_image``.  When supplied it is measured directly instead
        of hunting for the isthmus geometrically; see
        :meth:`_find_pedicle_from_label`.
    """

    # -- Coronal isthmus search parameters -------------------------------
    # Half-width of the midline band that separates body/lamina slices
    # from pedicle-zone slices.
    MIDLINE_BAND_MM: float = 3.0
    # Test midline occupancy near the body centre height, where the canal opens.
    MIDLINE_Z_HALF_HEIGHT_MM: float = 5.0
    # Only the first part of the corridor behind the body wall can supply the
    # isthmus. Farther back, the lamina can narrow again.
    PEDICLE_SEGMENT_DEPTH_MM: float = 15.0
    # L5 can retain a thin midline remnant below the canal. Use the loss of
    # substantial occupancy to locate the wall, then measure the first neck.
    L5_MIDLINE_OCCUPANCY_FRACTION: float = 1.0 / 3.0
    L5_ISTHMUS_DEPTH_MM: float = 5.0
    MIN_CORONAL_HEIGHT_MM: float = 6.0
    # Detached pieces beyond this distance from the main component's bounding
    # box do not contribute to body and pedicle measurements.
    MAX_COMPONENT_GAP_MM: float = 10.0
    # Smallest cross-section accepted as a pedicle.  Raised from the
    # original 10 mm2 because a nearest-neighbour-upsampled mask routinely
    # leaves a 12-15 mm2 fragment beside the real pedicle (spec W3: a 12.5 mm2
    # sliver at 8.8 mm lateral displacing a 99 mm2 pedicle at L2 right).
    MIN_PEDICLE_AREA_MM2: float = 20.0
    # Narrowest cross-section accepted as a pedicle candidate.  A pedicle is
    # never 1-2 voxels across; a stair step is.
    MIN_SLICE_WIDTH_MM: float = 2.0
    # Furthest a corridor's cross-section centroid may move between
    # neighbouring coronal slices and still be the same pedicle.  The pedicle
    # funnels gently; a jump this size is a different structure.
    MAX_TRACK_JUMP_MM: float = 4.0
    # Slices the corridor may go untracked before the walk ends.  A stair-step
    # notch can erase one or two cross-sections without ending the pedicle.
    MAX_TRACK_GAP_SLICES: int = 3
    # Accepted lateral offset of a pedicle centroid from the midline.
    MIN_LATERAL_MM: float = 3.0
    MAX_LATERAL_MM: float = 40.0
    # Tolerance on the vertebra z-range when accepting a candidate.
    Z_RANGE_MARGIN_MM: float = 5.0
    # Below this |Y| the fitted axis is considered unreliable.
    MIN_AXIS_AP_COMPONENT: float = 0.3
    # A record still counts as pedicle (rather than flaring lamina) while its
    # area stays within this multiple of the isthmus area.  The pedicle/lamina
    # step is large (the anatomical phantom jumps 73 -> 106 mm2 the moment the
    # arch joins), so a quarter over the isthmus separates them with margin
    # while still spanning a real pedicle's gentle funnel.
    PEDICLE_WINDOW_AREA_RATIO: float = 1.25
    # Fewest window records needed to fit an axis through their centroids.
    MIN_AXIS_WINDOW_RECORDS: int = 3
    # Shortest AP travel the centroid track may be fitted over.  On a
    # CT-guided refined mask (0.39 mm coronal voxels) the area-ratio window is
    # 3-4 records = 1.2-1.6 mm, over which a single 1.0 mm slice of stair-step
    # drift swings the SVD by more than 40 degrees.  Five millimetres is short
    # enough to stay inside a real pedicle's isthmus and long enough that one
    # voxel of drift is a small angle.
    MIN_AXIS_WINDOW_MM: float = 5.0
    # Largest cranio-caudal rise the fitted axis may have per unit of AP
    # travel.  Thoracolumbar pedicles run within about 25 degrees of the axial
    # plane; 0.7 (35 degrees) keeps the margin a lordotic level needs when the
    # slices are not square to the endplate, and still refuses the fits that
    # break the planner -- the sample CT's L2-left came back at 42 degrees
    # caudal, which no L2 pedicle does.  Such a fit is discarded in favour of
    # body centre -> isthmus.
    MAX_AXIS_TILT_RATIO: float = 0.7
    #: Anatomical seed directions toward the promontory, independent of the screw cap.
    S1_CORRIDOR_CONVERGENCE_RANGE_DEG = (20.0, 40.0)
    #: Lateral half-width of each target's anterior-wall search (mm).
    S1_TARGET_X_BAND_MM = 5.0
    #: S1 targets sit this far behind the local anterior cortex (mm).
    S1_TARGET_INSET_MM = 5.0
    #: Shortest and longest unbroken S1 bone run that counts as a corridor (mm).
    S1_MIN_CORRIDOR_MM = 30.0
    S1_MAX_CORRIDOR_MM = 70.0
    #: Length dropped at each end of an S1 run before its clearance (mm).
    S1_END_TRIM_MM = 5.0
    # Fewest labelled voxels on one side before that side is measured.  Below
    # this the label is a speck of leakage rather than a pedicle.
    MIN_LABEL_SIDE_VOXELS: int = 20
    # Plausible minimum transverse pedicle width per level class (mm).  A
    # measurement outside its band is a segmentation or measurement artefact,
    # not a narrow pedicle: the bands are wide enough to contain every real
    # thoracolumbar pedicle and every dysplastic one worth planning around.
    LUMBAR_WIDTH_RANGE_MM: Tuple[float, float] = (5.0, 22.0)
    THORACIC_WIDTH_RANGE_MM: Tuple[float, float] = (3.5, 18.0)
    # How far an axial re-check component's centroid may sit from the recorded
    # isthmus centre before it is refused (mm).  At the isthmus the pedicle is
    # usually continuous with the body, so the *nearest* non-body component is
    # often a transverse-process or spinous fragment several centimetres away;
    # a 30x15-voxel TP fragment at 0.39 mm measures about 5.9 mm, which lands
    # inside the lumbar band and silently replaced the real width.  Ten
    # millimetres is wider than any isthmus centroid offset and far short of
    # the transverse process.
    MAX_AXIAL_RECHECK_OFFSET_MM: float = 10.0

    def __init__(
        self,
        mask_image: sitk.Image,
        ct_image: Optional[sitk.Image] = None,
        pedicle_mask: Optional[np.ndarray] = None,
    ) -> None:
        self._mask_image = mask_image
        self._ct_image = ct_image

        # Pre-compute numpy array and geometry once.
        # sitk.GetArrayFromImage returns shape (z, y, x).
        self._mask_array: np.ndarray = sitk.GetArrayFromImage(mask_image)
        self._spacing: Tuple[float, float, float] = mask_image.GetSpacing()  # (sx, sy, sz)
        self._origin: Tuple[float, float, float] = mask_image.GetOrigin()

        if pedicle_mask is not None:
            pedicle_mask = np.asarray(pedicle_mask)
            if pedicle_mask.shape != self._mask_array.shape:
                raise ValueError(
                    "pedicle_mask shape "
                    f"{pedicle_mask.shape} does not match the vertebra mask "
                    f"{self._mask_array.shape}; both must be (z, y, x) on the "
                    "same grid"
                )
            pedicle_mask = pedicle_mask.astype(bool, copy=False)
        self._pedicle_mask: Optional[np.ndarray] = pedicle_mask
        # Index list of the label, resolved once: intersecting it with a
        # vertebra is then a gather over the labelled voxels alone, never a
        # full-volume boolean temporary per vertebra.
        self._pedicle_voxels: Optional[np.ndarray] = (
            None if pedicle_mask is None else np.argwhere(pedicle_mask)
        )

    # ------------------------------------------------------------------
    # Index <-> physical helpers
    # ------------------------------------------------------------------

    def _ijk_to_lps(self, i: int, j: int, k: int) -> np.ndarray:
        """Convert *ijk* voxel index to LPS physical coordinates.

        Uses SimpleITK's ``TransformIndexToPhysicalPoint`` which
        accounts for origin, spacing **and** direction cosines.
        """
        # sitk index order: (x=i, y=j, z=k)
        pt = self._mask_image.TransformIndexToPhysicalPoint((int(i), int(j), int(k)))
        return np.array(pt, dtype=np.float64)

    def _continuous_ijk_to_lps(self, i: float, j: float, k: float) -> np.ndarray:
        """Convert a *continuous* ijk index to LPS physical coordinates."""
        pt = self._mask_image.TransformContinuousIndexToPhysicalPoint(
            (float(i), float(j), float(k))
        )
        return np.array(pt, dtype=np.float64)

    def _indices_centroid_lps(self, indices_zyx: np.ndarray) -> np.ndarray:
        """Compute the physical-space centroid of a set of voxels.

        Parameters
        ----------
        indices_zyx : ndarray, shape (N, 3)
            Voxel indices in *(z, y, x)* order — the native order from
            ``np.argwhere`` on the sitk array.
        """
        mean_zyx = indices_zyx.mean(axis=0)
        return self._continuous_ijk_to_lps(mean_zyx[2], mean_zyx[1], mean_zyx[0])

    def _indices_to_lps(self, indices_zyx: np.ndarray) -> np.ndarray:
        """Convert an array of z-y-x indices to physical LPS coordinates."""
        indices_ijk = indices_zyx[:, ::-1].astype(np.float64, copy=False)
        scaled = indices_ijk * np.asarray(self._spacing, dtype=np.float64)
        direction = np.asarray(
            self._mask_image.GetDirection(),
            dtype=np.float64,
        ).reshape(3, 3)
        origin = np.asarray(self._origin, dtype=np.float64)
        return scaled @ direction.T + origin

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def get_available_vertebrae(self) -> List[Vertebra]:
        """Extract all vertebrae present in the mask.

        Returns a list of ``Vertebra`` objects sorted by label id
        (ascending).  Labels not found in the mask are silently skipped.
        """
        unique_labels = set(np.unique(self._mask_array).astype(int))
        vertebrae: List[Vertebra] = []

        for label_id in sorted(VERTEBRA_LABELS.keys()):
            if label_id not in unique_labels:
                continue

            name = VERTEBRA_LABELS[label_id]
            indices_zyx = np.argwhere(self._mask_array == label_id)  # (N, 3) z,y,x

            if indices_zyx.shape[0] == 0:
                continue

            # Build ijk index array (x, y, z) for the Vertebra dataclass.
            ijk = indices_zyx[:, ::-1].copy()  # flip to (x, y, z)

            # Centroid in LPS
            centroid = self._indices_centroid_lps(indices_zyx)

            # Bounding box in LPS
            min_zyx = indices_zyx.min(axis=0)
            max_zyx = indices_zyx.max(axis=0)
            bb_min = self._ijk_to_lps(int(min_zyx[2]), int(min_zyx[1]), int(min_zyx[0]))
            bb_max = self._ijk_to_lps(int(max_zyx[2]), int(max_zyx[1]), int(max_zyx[0]))
            # Ensure min <= max per axis after physical transform.
            bb_lo = np.minimum(bb_min, bb_max)
            bb_hi = np.maximum(bb_min, bb_max)

            # Volume (mm^3) = voxel_count * voxel_volume
            sx, sy, sz = self._spacing
            voxel_volume = sx * sy * sz
            volume_mm3 = float(indices_zyx.shape[0]) * voxel_volume

            vertebrae.append(
                Vertebra(
                    label=label_id,
                    name=name,
                    centroid_lps=centroid,
                    bounding_box=(bb_lo, bb_hi),
                    volume_mm3=volume_mm3,
                    mask_indices=ijk,
                )
            )

        return vertebrae

    # ------------------------------------------------------------------
    # Pedicle analysis
    # ------------------------------------------------------------------

    def analyze_pedicle(self, vertebra: Vertebra) -> PedicleAnalysisResult:
        """Analyze pedicle morphology for a single vertebra.

        Algorithm overview
        ------------------
        1. Extract the binary mask for this vertebra and estimate the
           vertebral body centre from its anterior portion.
        2. **Preferred** — pedicle subregion label
           (:meth:`_find_pedicle_from_label`): when a ``pedicle_mask``
           was supplied, measure the isthmus inside the labelled corridor
           instead of inferring where it is.
        3. **Primary** — coronal isthmus search
           (:meth:`_find_pedicle_coronal`): walk coronal slices
           posteriorly from the body centre, isolate the pedicle zone
           between the posterior body wall and the lamina, and take the
           narrowest cross-section on each side.  Runs only for the sides
           the label did not supply.
        4. **Fallback** — axial connected-component search: label each
           axial slice and treat the smaller lateral components as
           pedicles.  Runs for any side the two passes above still left
           unmeasured, not only when they found nothing at all.

        ``result.method`` records the paths that produced the pedicle
        data, ``+``-joined in the order they ran.  ``result.success`` is
        set once *either* side is measured; a side no path could find is
        left ``None`` and named in ``result.warnings``, so a caller that
        needs both must check the two sides rather than ``success``.
        """
        result = PedicleAnalysisResult(vertebra=vertebra)

        # Skip labels where pedicle analysis is not applicable.
        if vertebra.label in _SKIP_PEDICLE_LABELS:
            result.warnings.append(
                f"Pedicle analysis skipped for {vertebra.name} (not applicable)"
            )
            return result

        binary = (self._mask_array == vertebra.label).astype(np.uint8)

        indices_zyx = np.argwhere(binary)
        if indices_zyx.size == 0:
            result.warnings.append("No voxels found for vertebra mask")
            return result
        indices_zyx = self._drop_remote_components(binary, indices_zyx)

        # Determine the axial (z) range after excluding remote fragments.
        z_min, z_max = int(indices_zyx[:, 0].min()), int(indices_zyx[:, 0].max())

        if z_max - z_min < 1:
            result.warnings.append("Vertebra too thin in z-direction for pedicle analysis")
            return result

        # Collect left/right pedicle voxels across the full vertebra height.
        left_voxels_zyx: List[np.ndarray] = []
        right_voxels_zyx: List[np.ndarray] = []
        left_areas: Dict[int, float] = {}
        right_areas: Dict[int, float] = {}

        body_center = self._estimate_body_center(binary, indices_zyx)
        result.vertebral_body_center = body_center
        body_center_ijk: Optional[Tuple[float, float, float]] = None
        if body_center is not None:
            (
                result.upper_endplate_normal,
                result.endplate_fit_rmse_mm,
            ) = self._estimate_upper_endplate_normal(
                indices_zyx,
                body_center,
            )
            if (
                result.endplate_fit_rmse_mm is not None
                and result.endplate_fit_rmse_mm > ENDPLATE_FIT_RMSE_WARNING_MM
            ):
                result.warnings.append(
                    endplate_fit_warning(result.endplate_fit_rmse_mm)
                )
            body_center_ijk = self._mask_image.TransformPhysicalPointToContinuousIndex(
                tuple(float(v) for v in body_center)
            )

        # --- Preferred: measure the pedicle subregion label directly --------
        # Warnings from both searches are held back, tagged with the side they
        # concern, rather than recorded immediately: a side a later pass finds
        # anyway would only mislead the UI.  Only the ones still unresolved at
        # the end are reported.
        held_warnings: List[Tuple[str, str]] = []
        label_sides: List[str] = []
        if body_center_ijk is not None and self._pedicle_mask is not None:
            # Intersect the label with this vertebra once, not once per side.
            all_pedicle = self._pedicle_voxels
            inside = binary[all_pedicle[:, 0], all_pedicle[:, 1], all_pedicle[:, 2]] != 0
            pedicle_voxels = all_pedicle[inside]
            for side in ("left", "right"):
                found = self._find_pedicle_from_label(
                    pedicle_voxels, body_center_ijk, side
                )
                if found is None:
                    held_warnings.append(
                        (side, f"No {side} pedicle found in the pedicle subregion label")
                    )
                    continue
                label_sides.append(side)
                self._record_side(result, side, found)

        # --- Primary: coronal cross-section isthmus search ------------------
        coronal_found = False
        earlier_coronal: Dict[str, dict] = {}
        if body_center_ijk is not None:
            earlier = PedicleAnalysisResult(vertebra=vertebra, vertebral_body_center=body_center)
            for side in ("left", "right"):
                if side in label_sides:
                    continue
                if vertebra.label == 27:
                    old = self._find_pedicle_coronal(binary, body_center_ijk, (z_min, z_max), side)
                    if old is not None:
                        earlier_coronal[side] = old
                        self._record_side(earlier, side, old)
                        earlier.success = True
                found = self._find_pedicle_coronal(
                    binary,
                    body_center_ijk,
                    (z_min, z_max),
                    side,
                    l5=vertebra.label == 27,
                )
                if found is None:
                    held_warnings.append(
                        (side, f"No {side} pedicle found by coronal isthmus search")
                    )
                    continue
                coronal_found = True
                self._record_side(result, side, found)
            if earlier.success:
                self._apply_plausibility_gate(earlier, binary)
                result.earlier_l5_coronal = earlier

        # Name the paths that actually produced the recorded geometry; the axial
        # pass appends itself below if it contributes a side.
        methods: List[str] = []
        if label_sides:
            methods.append("subregion_label")
        if coronal_found:
            methods.append("coronal_isthmus")

        # A side neither path recorded still gets the axial search: half a
        # construct is not an answer, and until now one recorded side ended the
        # analysis for both.
        missing_sides = [
            side
            for side in ("left", "right")
            if self._recorded_center(result, side) is None
        ]
        if not missing_sides:
            self._report_held_warnings(result, held_warnings)
            result.method = "+".join(methods)
            result.success = True
            self._aim_s1_axes(result, binary)
            self._apply_plausibility_gate(result, binary)
            return result

        # --- Fallback: axial connected-component search ---------------------
        sx, sy, _ = self._spacing
        voxel_area_mm2 = sx * sy
        for z in range(z_min, z_max + 1):
            axial_slice = binary[z]
            if axial_slice.sum() == 0:
                continue

            labeled, n_components = ndi.label(axial_slice)
            if n_components < 2:
                # Need at least 2 components to separate body from pedicle.
                continue

            # Collect per-component info.
            components = []
            for comp_id in range(1, n_components + 1):
                components.append(np.argwhere(labeled == comp_id))  # (N, 2) -> (y, x)

            # Sort by area descending — largest is typically the vertebral body.
            components.sort(key=len, reverse=True)

            # The vertebral body is the largest component whose centroid is
            # close to the overall centroid.  Pedicles are the smaller
            # components on each side.
            for yx in components[1:]:
                area = len(yx)
                width_mm = (np.ptp(yx[:, 1]) + 1) * sx
                if area * voxel_area_mm2 < self.MIN_PEDICLE_AREA_MM2:
                    continue
                if width_mm < self.MIN_SLICE_WIDTH_MM:
                    continue
                zyx = np.column_stack([np.full(area, z), yx])
                center = self._indices_centroid_lps(zyx)
                if body_center is None or center[1] < body_center[1]:
                    continue
                if center[0] > body_center[0]:
                    # +X in LPS = patient Left
                    left_voxels_zyx.append(zyx)
                    left_areas[z] = left_areas.get(z, 0) + area
                elif center[0] < body_center[0]:
                    right_voxels_zyx.append(zyx)
                    right_areas[z] = right_areas.get(z, 0) + area

        # Analyze each side independently.
        axial_found = False

        for side, voxels_list, areas_dict, _set_center, _set_axis, _set_width in [
            ("left", left_voxels_zyx, left_areas,
             "_left_center", "_left_axis", "_left_width"),
            ("right", right_voxels_zyx, right_areas,
             "_right_center", "_right_axis", "_right_width"),
        ]:
            if side not in missing_sides:
                continue        # already measured by the label or coronal path
            if not voxels_list:
                held_warnings.append((side, f"No {side} pedicle detected"))
                continue
            all_voxels = np.vstack(voxels_list)  # (M, 3) z,y,x

            # --- Isthmus: slice with minimum cross-section area ---
            if areas_dict:
                isthmus_z = min(areas_dict, key=areas_dict.get)
            else:
                isthmus_z = int(np.median(all_voxels[:, 0]))

            # Isthmus centre in LPS — use 3-slice region around minimum
            isthmus_mask = np.abs(all_voxels[:, 0] - isthmus_z) <= 1
            isthmus_voxels = all_voxels[isthmus_mask]
            if isthmus_voxels.shape[0] == 0:
                isthmus_voxels = all_voxels

            isthmus_center = self._indices_centroid_lps(isthmus_voxels)
            if (
                vertebra.label == 27 and body_center is not None
                and abs(isthmus_center[0] - body_center[0]) < self.MIN_LATERAL_MM
            ):
                held_warnings.append((side, f"No {side} pedicle detected"))
                continue
            axial_found = True

            # --- Pedicle axis via PCA ---
            # Use voxels within a few slices of the isthmus.
            margin = max(3, (z_max - z_min) // 3)
            near_mask = np.abs(all_voxels[:, 0] - isthmus_z) <= margin
            pca_voxels = all_voxels[near_mask]
            if pca_voxels.shape[0] < 3:
                pca_voxels = all_voxels

            axis = self._compute_pedicle_axis(pca_voxels)
            if (
                abs(float(axis[1])) < self.MIN_AXIS_AP_COMPONENT
                or self._is_overtilted(axis)
            ):
                # The axial pass gathers its cloud slice by slice, so a
                # stair-stepped or obliquely drawn corridor tips its principal
                # axis out of the AP direction as readily as the coronal fit --
                # and this path never had a guard at all.  Same answer as the
                # other two: body centre -> isthmus, oriented posteriorly.
                axis = self._body_centre_axis(isthmus_center, body_center)

            # --- Minimum transverse width ---
            # One slice only: the width is area / extent of a single section,
            # so pooling the neighbours above would multiply it by their count.
            width_voxels = all_voxels[all_voxels[:, 0] == isthmus_z]
            width = self._measure_pedicle_width(width_voxels, voxel_area_mm2)

            # Store results.  This path has only the one width estimate, so it
            # is its own lower bound -- leaving the bound at its 0.0 default
            # would read as a 0 mm pedicle rather than as "not cross-checked".
            if side == "left":
                result.left_pedicle_center = isthmus_center
                result.left_pedicle_axis = axis
                result.left_pedicle_width = width
                result.left_width_lower_bound_mm = width
            else:
                result.right_pedicle_center = isthmus_center
                result.right_pedicle_axis = axis
                result.right_pedicle_width = width
                result.right_width_lower_bound_mm = width

        # Retain the primary and axial L5 measurements when either succeeds.
        # A thin corridor that both missed can still use the earlier search.
        for side, found in earlier_coronal.items():
            if self._recorded_center(result, side) is None:
                self._record_side(result, side, found)
                if "coronal_isthmus" not in methods:
                    methods.append("coronal_isthmus")

        if axial_found:
            methods.append("axial_components")

        still_missing = self._report_held_warnings(result, held_warnings)

        # Mark success when at least one pedicle was found.
        if len(still_missing) < 2:
            result.method = "+".join(methods)
            result.success = True

        # The gate runs last on both exits: it may append to `method`, so it
        # has to see the method the detection paths settled on.
        self._aim_s1_axes(result, binary)
        self._apply_plausibility_gate(result, binary)
        return result

    def _drop_remote_components(
        self, binary: np.ndarray, indices_zyx: np.ndarray,
    ) -> np.ndarray:
        """Discard detached fragments far from the largest component in the analysis mask."""
        start = indices_zyx.min(axis=0)
        stop = indices_zyx.max(axis=0) + 1
        crop = binary[tuple(slice(lo, hi) for lo, hi in zip(start, stop, strict=True))]
        labeled, count = ndi.label(crop)
        if count <= 1:
            return indices_zyx

        largest = int(np.argmax(np.bincount(labeled.ravel())[1:])) + 1
        boxes = ndi.find_objects(labeled)
        main_box = boxes[largest - 1]
        keep = np.ones(count + 1, dtype=bool)
        keep[0] = False
        spacing_zyx = self._spacing[::-1]
        for component, box in enumerate(boxes, start=1):
            gap_zyx_mm = [
                max(0, main.start - part.stop, part.start - main.stop) * spacing
                for main, part, spacing in zip(main_box, box, spacing_zyx, strict=True)
            ]
            keep[component] = np.linalg.norm(gap_zyx_mm) <= self.MAX_COMPONENT_GAP_MM
        if keep[1:].all():
            return indices_zyx

        crop[:] = keep[labeled]
        return np.argwhere(crop) + start

    def _report_held_warnings(
        self,
        result: PedicleAnalysisResult,
        held_warnings: List[Tuple[str, str]],
    ) -> Set[str]:
        """Split the held-back misses into UI warnings and log-only provenance.

        A side every path failed on is named in ``result.warnings`` so the UI
        can say which half of the level is gone.  A miss a *later* pass repaired
        is not the surgeon's problem — warning about it would only mislead — but
        it is still provenance: a pedicle absent from the subregion label says
        something about the label, so it goes to the log rather than nowhere.

        Returns the sides still unmeasured.
        """
        still_missing = {
            side
            for side in ("left", "right")
            if self._recorded_center(result, side) is None
        }
        for side, message in held_warnings:
            if side in still_missing:
                result.warnings.append(message)
            else:
                logger.info(
                    "%s: %s (a later pass measured the %s side anyway)",
                    result.vertebra.name,
                    message,
                    side,
                )
        return still_missing

    @staticmethod
    def _recorded_center(
        result: PedicleAnalysisResult, side: str
    ) -> Optional[np.ndarray]:
        """This side's isthmus centre, or ``None`` if no path has produced one."""
        return (
            result.left_pedicle_center if side == "left" else result.right_pedicle_center
        )

    @staticmethod
    def _record_side(
        result: PedicleAnalysisResult,
        side: str,
        found: Dict[str, object],
    ) -> None:
        """Copy one ``_find_pedicle_*`` record onto *result* for *side*."""
        if "legacy_width_mm" in found:
            result.legacy_pedicle_widths[side] = float(found["legacy_width_mm"])
        if side == "left":
            result.left_pedicle_center = found["center_lps"]
            result.left_pedicle_axis = found["axis_lps"]
            result.left_pedicle_width = found["width_mm"]
            result.left_width_lower_bound_mm = found["width_lower_bound_mm"]
            result.left_pedicle_height = found["height_mm"]
            result.left_pedicle_inferior_medial_lps = found["inferior_medial_lps"]
        else:
            result.right_pedicle_center = found["center_lps"]
            result.right_pedicle_axis = found["axis_lps"]
            result.right_pedicle_width = found["width_mm"]
            result.right_width_lower_bound_mm = found["width_lower_bound_mm"]
            result.right_pedicle_height = found["height_mm"]
            result.right_pedicle_inferior_medial_lps = found["inferior_medial_lps"]

    def _inferior_medial_corner_lps(
        self,
        z_indices: np.ndarray,
        x_indices: np.ndarray,
        isthmus_j: int,
        side: str,
    ) -> np.ndarray:
        """LPS corner voxel of one isthmus slice: most inferior, then most medial.

        ``z_indices`` / ``x_indices`` are the slice's voxel indices.  The
        inferior end of the pedicle is the lowest ``z`` index and the medial
        side is the ``x`` index nearest the midline, which is the smaller ``x``
        for the patient's left (+X in LPS) and the larger one for the right —
        the same index-to-LPS orientation the rest of this module assumes.
        """
        z_min = int(np.min(z_indices))
        on_floor = x_indices[z_indices == z_min]
        x_medial = int(on_floor.min() if side == "left" else on_floor.max())
        return self._ijk_to_lps(x_medial, int(isthmus_j), z_min)

    def _find_pedicle_from_label(
        self,
        pedicle_voxels: np.ndarray,
        body_center_ijk: Tuple[float, float, float],
        side: str,
    ) -> Optional[Dict[str, object]]:
        """Measure one pedicle inside the supplied pedicle subregion label.

        The label already says which voxels are pedicle, so there is no
        posterior-wall / spinolaminar bracketing to do: the labelled
        corridor (already intersected with this vertebra by the caller) is
        split at the body centre, reduced to its largest connected
        component on this side (which drops leakage specks), and its
        narrowest coronal slice is the isthmus.

        The two end slices are ignored when picking that isthmus — they
        taper into the body and the lamina, so they are routinely the
        smallest cross-sections in the corridor without being the
        anatomical isthmus.  As in :meth:`_find_pedicle_coronal`, a
        corridor of uniform calibre ties across many slices, and the
        middle of the tied run is taken.

        Parameters
        ----------
        pedicle_voxels:
            ``(N, 3)`` array of ``(z, y, x)`` indices where the pedicle
            label and this vertebra's mask overlap.
        body_center_ijk:
            Vertebral body centre as a continuous ``(i, j, k)`` index.
        side:
            ``"left"`` (+X in LPS) or ``"right"`` (-X in LPS).

        Returns
        -------
        dict or None
            The same keys as :meth:`_find_pedicle_coronal`.  ``None``
            when this side holds too few labelled voxels to measure.
        """
        if pedicle_voxels.shape[0] == 0:
            return None

        sx, _, sz = self._spacing
        cx = float(body_center_ijk[0])

        lateral = (pedicle_voxels[:, 2] - cx) * (1.0 if side == "left" else -1.0)
        side_voxels = pedicle_voxels[lateral > 0]
        if side_voxels.shape[0] < self.MIN_LABEL_SIDE_VOXELS:
            return None

        # Largest connected component on this side (drops stray voxels).
        # Labelled inside the side's own bounding box rather than a
        # full-volume array: a whole-CT boolean would be hundreds of MB per
        # side per vertebra, and a tight crop holds every labelled voxel with
        # its neighbourhood intact, so the components come out identical.
        crop_lo = side_voxels.min(axis=0)
        local = side_voxels - crop_lo
        sub = np.zeros(tuple(int(n) for n in local.max(axis=0) + 1), dtype=bool)
        sub[local[:, 0], local[:, 1], local[:, 2]] = True
        labeled, n_components = ndi.label(sub)
        if n_components > 1:
            sizes = ndi.sum(sub, labeled, index=range(1, n_components + 1))
            largest = labeled == (int(np.argmax(sizes)) + 1)
            side_voxels = np.argwhere(largest) + crop_lo
            if side_voxels.shape[0] < self.MIN_LABEL_SIDE_VOXELS:
                return None

        js, counts = np.unique(side_voxels[:, 1], return_counts=True)
        areas = counts.astype(np.float64) * sx * sz
        widths = np.array(
            [
                float(
                    side_voxels[side_voxels[:, 1] == j][:, 2].max()
                    - side_voxels[side_voxels[:, 1] == j][:, 2].min()
                    + 1
                )
                * sx
                for j in js
            ],
            dtype=np.float64,
        )
        # Ignore the end slices that taper into body / lamina.
        interior = slice(1, -1) if js.size > 2 else slice(None)
        interior_js = js[interior]
        interior_areas = areas[interior]
        interior_widths = widths[interior]
        # A stair-stepped label leaves cross-sections narrower than any real
        # pedicle inside the corridor; they are not isthmus candidates.  When
        # the floors would reject every slice the corridor is uniformly thin
        # and the narrowest slice is still the best answer available.
        solid = (interior_areas >= self.MIN_PEDICLE_AREA_MM2) & (
            interior_widths >= self.MIN_SLICE_WIDTH_MM
        )
        candidate_areas = (
            np.where(solid, interior_areas, np.inf) if solid.any() else interior_areas
        )
        min_area = float(candidate_areas.min())
        tied = np.flatnonzero(candidate_areas == min_area)
        isthmus_j = int(interior_js[tied[tied.size // 2]])

        coords = side_voxels[side_voxels[:, 1] == isthmus_j]
        # Outer voxel-boundary extents, as in _find_pedicle_coronal, taken as
        # the median over the isthmus slice and its neighbours in the labelled
        # corridor and cross-checked against the inscribed diameter.
        isthmus_pos = int(np.flatnonzero(js == isthmus_j)[0])
        neighbour_js = js[max(0, isthmus_pos - 1):isthmus_pos + 2]
        neighbour_slices = [side_voxels[side_voxels[:, 1] == j] for j in neighbour_js]
        # `widths` already holds each slice's x-extent in mm, so the width
        # median is a slice of it rather than three more scans of side_voxels.
        width_extent_mm = float(
            np.median(widths[max(0, isthmus_pos - 1):isthmus_pos + 2])
        )
        height_mm = float(
            np.median(
                [
                    float(sl[:, 0].max() - sl[:, 0].min() + 1) * sz
                    for sl in neighbour_slices
                ]
            )
        )
        width_edt_mm = self._inscribed_width_mm(coords[:, [0, 2]], (sz, sx))
        width_mm = width_edt_mm
        width_lower_bound_mm = min(width_extent_mm, width_edt_mm)
        center = self._continuous_ijk_to_lps(
            float(coords[:, 2].mean()),
            float(isthmus_j),
            float(coords[:, 0].mean()),
        )

        axis = self._compute_pedicle_axis(side_voxels)
        if abs(float(axis[1])) < self.MIN_AXIS_AP_COMPONENT or self._is_overtilted(axis):
            # A cloud whose principal axis is not AP enough to trust, or one
            # that climbs out of the axial plane faster than it advances — fall
            # back on body centre -> isthmus, as the coronal search does.
            axis = self._body_centre_axis(
                center, self._continuous_ijk_to_lps(*body_center_ijk)
            )
        if axis[1] < 0:
            axis = -axis

        return {
            "center_lps": center,
            "axis_lps": axis,
            "width_mm": width_mm,
            "width_lower_bound_mm": width_lower_bound_mm,
            "legacy_width_mm": max(width_extent_mm, width_edt_mm),
            "height_mm": height_mm,
            "isthmus_j": isthmus_j,
            "inferior_medial_lps": self._inferior_medial_corner_lps(
                coords[:, 0], coords[:, 2], isthmus_j, side
            ),
            # The axis is fitted over the whole labelled corridor, so the
            # window it covers is that corridor's full coronal span.
            "isthmus_window_j": (int(js[0]), int(js[-1])),
        }

    @classmethod
    def _width_range_for(cls, name: str) -> Optional[Tuple[float, float]]:
        """The plausible width band for a level, or ``None`` when it is not gated.

        Only the named lumbar and thoracic levels have a band.  The sacrum is
        skipped before analysis starts, and S1's "pedicle" is the sacral ala,
        whose width has nothing to do with a thoracolumbar pedicle -- gating it
        against a lumbar band would flag every normal S1.
        """
        level = str(name).strip().upper()
        if len(level) < 2 or not level[1:].isdigit():
            return None
        number = int(level[1:])
        if level[0] == "L" and 1 <= number <= 5:
            return cls.LUMBAR_WIDTH_RANGE_MM
        if level[0] == "T" and 1 <= number <= 12:
            return cls.THORACIC_WIDTH_RANGE_MM
        return None

    def _axial_recheck_width(
        self,
        binary: np.ndarray,
        result: PedicleAnalysisResult,
        side: str,
    ) -> Optional[float]:
        """Re-measure one pedicle's width on the axial slice through its isthmus.

        The axial route cuts the corridor in a direction the coronal walk never
        does, so a corridor the coronal search reduced to a stair-step sliver
        gets a genuinely independent second opinion rather than the same number
        computed twice.  The vertebral body is the largest component of the
        slice and is dropped, exactly as the axial fallback in
        :meth:`analyze_pedicle` does; the pedicle is whichever remaining
        component is nearest the recorded isthmus centre.

        Candidates are refused unless they sit within
        :attr:`MAX_AXIAL_RECHECK_OFFSET_MM` of the recorded centre *and* on the
        same side of the body as it: without both, the nearest non-body
        component is routinely a posterior-element fragment whose width happens
        to fall inside the plausible band, and believing it replaced a real
        measurement with a fragment's.

        Returns ``None`` when the slice holds nothing but the body, or nothing
        near enough to be this pedicle -- a pedicle fused to the body in the
        axial plane has no second opinion to give, and an answer measured off
        the body (or off a transverse process) would be worse than none.
        """
        center = self._recorded_center(result, side)
        if center is None:
            return None
        index = self._mask_image.TransformPhysicalPointToContinuousIndex(
            tuple(float(v) for v in center)
        )
        z = int(round(index[2]))
        if not 0 <= z < binary.shape[0]:
            return None
        axial_slice = binary[z]
        labeled, n_components = ndi.label(axial_slice)
        if n_components < 2:
            return None
        sizes = ndi.sum(axial_slice, labeled, index=range(1, n_components + 1))
        body_id = int(np.argmax(sizes)) + 1
        sx, sy, _ = self._spacing
        target_yx = np.array([float(index[1]), float(index[0])])
        # Millimetres, not voxels: the in-plane spacings need not be equal, and
        # the cap below is an anatomical distance.
        scale_yx = np.array([float(sy), float(sx)])
        body_x = float(ndi.center_of_mass(axial_slice, labeled, body_id)[1])
        target_offset_mm = (target_yx[1] - body_x) * float(sx)
        best: Optional[Tuple[float, np.ndarray]] = None
        for comp_id in range(1, n_components + 1):
            if comp_id == body_id:
                continue
            coords = np.argwhere(labeled == comp_id)  # (n, 2) -> y, x
            centroid = coords.mean(axis=0)
            distance = float(np.linalg.norm((centroid - target_yx) * scale_yx))
            if distance > self.MAX_AXIAL_RECHECK_OFFSET_MM:
                continue                 # too far away to be this pedicle
            # Same side of the body as the recorded centre.  Skipped when the
            # centre sits essentially on the body's own column, where the sign
            # carries no information and the distance cap is the whole check.
            if abs(target_offset_mm) >= _AXIAL_RECHECK_SIDE_MARGIN_MM:
                comp_offset_mm = (float(centroid[1]) - body_x) * float(sx)
                if comp_offset_mm * target_offset_mm <= 0.0:
                    continue
            if best is None or distance < best[0]:
                best = (distance, coords)
        if best is None:
            return None
        voxels_zyx = np.column_stack([np.full(best[1].shape[0], z), best[1]])
        return float(self._measure_pedicle_width(voxels_zyx, sx * sy))

    def _apply_plausibility_gate(
        self,
        result: PedicleAnalysisResult,
        binary: np.ndarray,
    ) -> None:
        """Check each measured width against its level's plausible band.

        A width outside the band is a measurement failure rather than a narrow
        pedicle, so it is re-measured axially before it is believed.  A
        plausible second opinion replaces it and is recorded in
        :attr:`~src.core.vertebra.PedicleAnalysisResult.method`; when there is
        none, the original value is kept -- it is still the best number
        available -- and the side is flagged so the planner plans it under the
        narrow-pedicle policy and marks the level as uncertain.

        A replaced width takes its lower bound with it.  The bound belongs to
        the estimate that produced it, and the axial route has only the one
        estimate, so it becomes its own bound exactly as the axial fallback in
        :meth:`analyze_pedicle` does -- leaving the coronal bound in place
        would show a reviewer a floor higher than the width it sits under.
        """
        band = self._width_range_for(result.vertebra.name)
        if band is None:
            return
        lo, hi = band
        rechecked = False
        for side in ("left", "right"):
            if self._recorded_center(result, side) is None:
                continue
            width = (
                result.left_pedicle_width
                if side == "left"
                else result.right_pedicle_width
            )
            legacy_width = result.legacy_pedicle_widths.get(side, width)
            plausible = lo <= width <= hi
            legacy_plausible = lo <= legacy_width <= hi
            if plausible and legacy_plausible:
                continue
            second = self._axial_recheck_width(binary, result, side)
            if not legacy_plausible and second is not None and lo <= second <= hi:
                result.legacy_pedicle_widths[side] = second
            if plausible:
                continue
            if second is not None and lo <= second <= hi:
                logger.info(
                    "%s: %s pedicle width %.1f mm re-measured axially as %.1f mm",
                    result.vertebra.name,
                    side,
                    width,
                    second,
                )
                if side == "left":
                    result.left_pedicle_width = second
                    result.left_width_lower_bound_mm = second
                else:
                    result.right_pedicle_width = second
                    result.right_width_lower_bound_mm = second
                result.warnings.append(
                    f"{side} pedicle width re-measured axially "
                    f"({width:.1f} → {second:.1f} mm) — verify on CT"
                )
                rechecked = True
                continue
            if side not in result.width_flags:
                result.warnings.append(
                    f"{side} pedicle width {width:.1f} mm outside the expected "
                    f"{lo}–{hi} mm — verify manually"
                )
            result.width_flags[side] = "implausible"
        if rechecked and "axial_recheck" not in result.method:
            result.method = (
                f"{result.method}+axial_recheck" if result.method else "axial_recheck"
            )

    @staticmethod
    def _inscribed_width_mm(
        coords_zx: np.ndarray,
        sampling: Tuple[float, float],
    ) -> float:
        """The largest inscribed diameter of one cross-section, in mm."""
        return PedicleAnalyzer._inscribed_widths_mm(coords_zx, sampling)[0]

    @staticmethod
    def _inscribed_widths_mm(
        coords_zx: np.ndarray,
        sampling: Tuple[float, float],
    ) -> Tuple[float, float]:
        """Largest circular corridor and longest vertical chord, in mm.

        Measure to voxel faces on a half-voxel grid. Every nearest point on
        a background voxel is a face point or a corner on this grid. Keep
        candidate circle centres at voxel centres for a conservative width.
        The vertical chord is measured separately through consecutive
        foreground voxels in one column.
        """
        local = coords_zx - coords_zx.min(axis=0)
        section = np.zeros(tuple(local.max(axis=0) + 1), dtype=bool)
        section[local[:, 0], local[:, 1]] = True

        padded = np.pad(section, 1)
        background = np.zeros(tuple(2 * n - 1 for n in padded.shape), dtype=bool)
        background[::2, ::2] = ~padded
        background = ndi.maximum_filter(background, size=3)
        sz, sx = sampling
        distances = ndi.distance_transform_edt(~background, sampling=(sz / 2, sx / 2))
        radius = distances[::2, ::2].max()

        runs = np.zeros(section.shape[1], dtype=int)
        longest = 0
        for row in section:
            runs = np.where(row, runs + 1, 0)
            longest = max(longest, int(runs.max()))
        return 2.0 * float(radius), longest * sz

    @staticmethod
    def _track_candidate(
        candidates: List[Tuple[float, np.ndarray, float, float]],
        previous_zx_mm: Optional[Tuple[float, float]],
        max_jump_mm: float,
    ) -> Optional[np.ndarray]:
        """Pick this coronal slice's pedicle cross-section.

        The first slice of a corridor has nothing to follow, so it still takes
        the candidate nearest the midline -- the pedicle is medial to the
        transverse process and the facet.  Every slice after that follows the
        corridor by continuity instead: the candidate whose ``(z, x)`` centroid
        is closest to the previous record's, and only while that step stays
        under ``max_jump_mm``.  A medial fragment beside the real pedicle is
        then ignored rather than preferred, which is the failure the
        nearest-midline rule produces on a stair-stepped mask.

        ``candidates`` entries are ``(lateral_mm, coords_zx, centroid_z_mm,
        centroid_x_mm)``.  Returns the chosen ``coords_zx``, or ``None`` when
        this slice has no candidate within reach.
        """
        if not candidates:
            return None
        if previous_zx_mm is None:
            return min(candidates, key=lambda item: item[0])[1]
        best: Optional[Tuple[float, np.ndarray]] = None
        for _lateral_mm, coords, z_mm, x_mm in candidates:
            jump = float(np.hypot(z_mm - previous_zx_mm[0], x_mm - previous_zx_mm[1]))
            if jump > max_jump_mm:
                continue
            if best is None or jump < best[0]:
                best = (jump, coords)
        return None if best is None else best[1]

    def _find_pedicle_coronal(
        self,
        binary: np.ndarray,
        body_center_ijk: Tuple[float, float, float],
        z_range: Tuple[int, int],
        side: str,
        *,
        l5: bool = False,
    ) -> Optional[Dict[str, object]]:
        """Locate one pedicle by scanning coronal cross-sections.

        The scan walks posteriorly from the vertebral body centre.  It
        leaves the body at the first slice where the midline opens near
        body-centre height. The walk ends at the next closure or at
        ``PEDICLE_SEGMENT_DEPTH_MM`` behind that opening. At L5, sparse
        midline remnants count as open. Only the first
        ``L5_ISTHMUS_DEPTH_MM`` behind the opening can supply the isthmus.

        The two measurements are taken from different subsets of it:

        * the **isthmus** is the single narrowest recorded slice, and
          supplies the centre, width and height;
        * the **axis** is fitted over the contiguous run of records
          around the isthmus whose area stays within
          ``PEDICLE_WINDOW_AREA_RATIO`` of the minimum, which drops the
          laminar slices as soon as the cross-section starts to flare —
          widened, when that run is shorter than
          ``MIN_AXIS_WINDOW_MM`` of AP travel, until it is not.

        Parameters
        ----------
        binary:
            Vertebra mask as a ``(z, y, x)`` array.
        body_center_ijk:
            Vertebral body centre as a continuous ``(i, j, k)`` index.
        z_range:
            Inclusive ``(z_min, z_max)`` index range of the vertebra.
        side:
            ``"left"`` (+X in LPS) or ``"right"`` (-X in LPS).
        l5:
            Apply L5-specific posterior wall and isthmus criteria.

        Returns
        -------
        dict or None
            Keys ``center_lps``, ``axis_lps`` (posterior-oriented),
            ``width_mm``, ``height_mm``, ``isthmus_j``,
            ``inferior_medial_lps`` (the isthmus slice's inferior-medial
            corner voxel, the CBT entry landmark) and
            ``isthmus_window_j`` (the inclusive ``(j_lo, j_hi)`` slice
            range the axis was fitted over); ``None`` when fewer than
            two pedicle cross-sections were found.
        """
        sx, sy, sz = self._spacing
        cx, cy, cz = body_center_ijk
        body_center_lps = self._continuous_ijk_to_lps(*body_center_ijk)
        j_start = int(round(cy))
        lateral_sign = 1.0 if side == "left" else -1.0
        band = max(1, int(round(self.MIDLINE_BAND_MM / sx)))
        band_center = int(round(cx))
        lo = max(0, band_center - band)
        hi = min(binary.shape[2], band_center + band + 1)
        z_half = self.MIDLINE_Z_HALF_HEIGHT_MM / sz
        z_lo = max(z_range[0], math.ceil(cz - z_half))
        z_hi = min(z_range[1], math.floor(cz + z_half)) + 1
        midline_counts = np.count_nonzero(binary[z_lo:z_hi, j_start:, lo:hi], axis=(0, 2))
        body_peak = 0
        open_limit = 0.0
        records: List[Tuple[int, float, np.ndarray]] = []
        opening_j = None
        previous_zx_mm: Optional[Tuple[float, float]] = None
        gap = 0

        for j in range(j_start, binary.shape[1]):
            coronal = binary[:, j, :]  # (z, x)
            if opening_j is not None and (j - opening_j) * sy >= self.PEDICLE_SEGMENT_DEPTH_MM:
                break
            if not coronal.any():
                if records:
                    break
                continue

            occupancy = midline_counts[j - j_start]
            if opening_j is None:
                if l5:
                    body_peak = max(body_peak, occupancy)
                    open_limit = body_peak * self.L5_MIDLINE_OCCUPANCY_FRACTION
                if occupancy > open_limit:
                    continue
                opening_j = j
            elif occupancy > open_limit:
                break
            labeled, n_components = ndi.label(coronal)

            candidates: List[Tuple[float, np.ndarray, float, float]] = []
            for comp_id in range(1, n_components + 1):
                coords = np.argwhere(labeled == comp_id)  # (n, 2) -> z, x
                if coords.shape[0] * sx * sz < self.MIN_PEDICLE_AREA_MM2:
                    continue
                width_mm = float(
                    coords[:, 1].max() - coords[:, 1].min() + 1
                ) * sx
                if width_mm < self.MIN_SLICE_WIDTH_MM:
                    continue          # a stair-step sliver, not a pedicle
                if l5 and (np.ptp(coords[:, 0]) + 1) * sz < self.MIN_CORONAL_HEIGHT_MM:
                    continue
                # A pedicle stays on its side. A wide crossing comes from the posterior body or arch.
                medial_edge = coords[:, 1].min() if lateral_sign > 0 else coords[:, 1].max()
                if (medial_edge - cx) * lateral_sign < -band:
                    continue
                z_mean, x_mean = coords.mean(axis=0)
                center_lps = self._continuous_ijk_to_lps(x_mean, j, z_mean)
                lateral_mm = (center_lps[0] - body_center_lps[0]) * lateral_sign
                if not self.MIN_LATERAL_MM <= lateral_mm <= self.MAX_LATERAL_MM:
                    continue
                margin = self.Z_RANGE_MARGIN_MM / sz
                if not z_range[0] - margin <= z_mean <= z_range[1] + margin:
                    continue
                candidates.append(
                    (
                        lateral_mm,
                        coords,
                        z_mean * sz,
                        x_mean * sx,
                    )
                )

            chosen = self._track_candidate(
                candidates, previous_zx_mm, self.MAX_TRACK_JUMP_MM
            )
            if chosen is None:
                # A corridor that loses its cross-section for a slice or two is
                # still a corridor; one that loses it for longer has ended.
                if records:
                    gap += 1
                    if gap > self.MAX_TRACK_GAP_SLICES:
                        break
                continue
            gap = 0
            previous_zx_mm = (
                float(chosen[:, 0].mean()) * sz,
                float(chosen[:, 1].mean()) * sx,
            )
            records.append((j, chosen.shape[0] * sx * sz, chosen))

        isthmus_records = records
        if l5 and opening_j is not None:
            isthmus_records = [
                rec for rec in records if (rec[0] - opening_j) * sy < self.L5_ISTHMUS_DEPTH_MM
            ]
        if len(isthmus_records) < 2:
            return None

        # Isthmus = narrowest cross-section.  A corridor of uniform calibre
        # ties across several slices, so take the middle of the tied
        # minimum-area records (which need not be contiguous).
        min_area = min(area for _, area, _ in isthmus_records)
        tied_indices = [i for i, record in enumerate(isthmus_records) if record[1] == min_area]
        isthmus_index = tied_indices[len(tied_indices) // 2]
        isthmus_j, _, coords = records[isthmus_index]

        # Extents are outer voxel-boundary extents (max - min + 1 voxels), so
        # they over-read the underlying continuous extent by one voxel.  A
        # single slice of a stair-stepped mask is not trustworthy on its own,
        # so the extents are the median over the isthmus and its neighbours in
        # the recorded corridor (fewer at a corridor end).
        neighbourhood = records[max(0, isthmus_index - 1):isthmus_index + 2]
        width_extent_mm = float(
            np.median(
                [
                    float(rec[2][:, 1].max() - rec[2][:, 1].min() + 1) * sx
                    for rec in neighbourhood
                ]
            )
        )
        height_mm = float(
            np.median(
                [
                    float(rec[2][:, 0].max() - rec[2][:, 0].min() + 1) * sz
                    for rec in neighbourhood
                ]
            )
        )
        width_edt_mm = self._inscribed_width_mm(coords, (sz, sx))
        width_mm = width_edt_mm
        width_lower_bound_mm = min(width_extent_mm, width_edt_mm)
        center = self._continuous_ijk_to_lps(
            float(coords[:, 1].mean()),
            float(isthmus_j),
            float(coords[:, 0].mean()),
        )

        # Pedicle window: the contiguous run of records around the isthmus
        # whose cross-section has not yet flared into the laminar arch.
        area_limit = min_area * self.PEDICLE_WINDOW_AREA_RATIO
        lo_index = isthmus_index
        while lo_index > 0 and records[lo_index - 1][1] <= area_limit:
            lo_index -= 1
        hi_index = isthmus_index
        while hi_index + 1 < len(records) and records[hi_index + 1][1] <= area_limit:
            hi_index += 1
        # A direction fitted over a millimetre of AP travel is noise: widen the
        # window until it spans a real length, whatever the areas say.
        lo_index, hi_index = self._extend_axis_window(records, lo_index, hi_index)

        axis = self._fit_axis_through_centroids(records[lo_index:hi_index + 1])
        if axis is None or (l5 and lateral_sign * axis[0] * axis[1] < 0.0):
            # Too few slices, a corridor whose centroids do not track the AP
            # direction, or one that climbs out of the axial plane faster than
            # it advances — fall back on body centre -> isthmus.
            # Also refuse an L5 fit that points medially towards the posterior
            # entry and would diverge on insertion.
            axis = self._body_centre_axis(center, body_center_lps)
        if axis[1] < 0:
            axis = -axis

        return {
            "center_lps": center,
            "axis_lps": axis,
            "width_mm": width_mm,
            "width_lower_bound_mm": width_lower_bound_mm,
            "legacy_width_mm": max(width_extent_mm, width_edt_mm),
            "height_mm": height_mm,
            "isthmus_j": int(isthmus_j),
            "inferior_medial_lps": self._inferior_medial_corner_lps(
                coords[:, 0], coords[:, 1], isthmus_j, side
            ),
            "isthmus_window_j": (int(records[lo_index][0]), int(records[hi_index][0])),
        }

    def _extend_axis_window(
        self,
        records: List[Tuple[int, float, np.ndarray]],
        lo_index: int,
        hi_index: int,
    ) -> Tuple[int, int]:
        """Widen ``records[lo_index:hi_index + 1]`` to :attr:`MIN_AXIS_WINDOW_MM`.

        The area-ratio window says which slices are *pedicle*; it says nothing
        about whether they are enough slices to fit a direction to.  On a fine
        coronal grid they routinely are not — three 0.39 mm slices span 1.2 mm,
        and one voxel of stair-step drift across that baseline tilts the fit by
        tens of degrees.

        Slices are added alternately in front of and behind the window, over
        the recorded corridor and ignoring the area ratio (they only steady the
        direction; the isthmus, width and height are already measured), until
        the window spans ``MIN_AXIS_WINDOW_MM`` of AP travel or the corridor
        runs out.  A corridor shorter than that is used whole.
        """
        _, sy, _ = self._spacing
        last = len(records) - 1
        extend_lo = True
        while (records[hi_index][0] - records[lo_index][0] + 1) * sy < (
            self.MIN_AXIS_WINDOW_MM
        ):
            if lo_index == 0 and hi_index == last:
                break                  # the whole corridor is shorter than that
            if extend_lo and lo_index > 0:
                lo_index -= 1
            elif hi_index < last:
                hi_index += 1
            elif lo_index > 0:
                # The posterior end is exhausted; keep widening towards the
                # body.  The break above means this arm always has room.
                lo_index -= 1
            extend_lo = not extend_lo
        return lo_index, hi_index

    def _fit_axis_through_centroids(
        self,
        window: List[Tuple[int, float, np.ndarray]],
    ) -> Optional[np.ndarray]:
        """Fit the pedicle axis to the per-slice centroids of *window*.

        The centroid track follows the corridor's own AP course, unlike a
        PCA over the voxel cloud, which is dominated by whichever axis of
        the cross-section happens to be widest.  Returns ``None`` when the
        window is too short or the fitted direction is not AP enough to
        trust.
        """
        if len(window) < self.MIN_AXIS_WINDOW_RECORDS:
            return None

        centroids_zyx = np.array(
            [
                [
                    float(rec_coords[:, 0].mean()),
                    float(rec_j),
                    float(rec_coords[:, 1].mean()),
                ]
                for rec_j, _, rec_coords in window
            ],
            dtype=np.float64,
        )
        points = self._indices_to_lps(centroids_zyx)
        centred = points - points.mean(axis=0)
        _, _, vh = np.linalg.svd(centred, full_matrices=False)
        axis = vh[0]
        norm = float(np.linalg.norm(axis))
        if norm <= 1e-12:
            return None
        axis = axis / norm
        if abs(float(axis[1])) < self.MIN_AXIS_AP_COMPONENT:
            return None
        if self._is_overtilted(axis):
            return None
        return axis

    @classmethod
    def _is_overtilted(cls, axis: np.ndarray) -> bool:
        """True when *axis* rises out of the axial plane by more than
        atan(MAX_AXIS_TILT_RATIO) -- about 35 deg for the current 0.7 ratio.

        A pedicle runs very nearly axially.  A fit that climbs faster than it
        advances is an artefact of a short or drifting centroid track, and
        following it lands the entry point a centimetre off the isthmus.
        """
        return abs(float(axis[2])) > cls.MAX_AXIS_TILT_RATIO * abs(float(axis[1]))

    def _aim_s1_axes(self, result: PedicleAnalysisResult, binary: np.ndarray) -> None:
        """Re-place each S1 corridor along the longest bone run to the promontory.

        The S1 label holds the body and the posterior arch, with the canal a
        hole between them, and the ala is mostly sacrum.  The isthmus search
        therefore tends to settle on the lamina behind the canal, and its axis
        on the ala; following either lands the entry on the midline or finds
        no corridor at all.  Anatomical seed lines traverse the pedicle
        toward the anterior cortex near the midline, converging 20-40 deg and
        running parallel to the upper endplate. These directions seed the
        screw search, which enforces its own convergence cap. Lines are cast
        back from targets just behind the local anterior cortex. Among those
        with an unbroken S1 bone run of at least ``S1_MIN_CORRIDOR_MM``, the
        one with the largest minimum core clearance sets this side's centre
        and posterior axis. Its width uses the lower quartile of the core
        clearance samples, so a brief endplate graze has less influence.
        A side without such a run keeps what it had, as does a side no search
        found. An
        endplate steeper than 45 deg along a line is not trusted for that
        line, which then stays in the axial plane.
        """
        body = result.vertebral_body_center
        if result.vertebra.label != 26 or body is None:
            return
        body = np.asarray(body, dtype=np.float64)
        bone_idx = np.argwhere(binary)
        if not bone_idx.size:
            return
        points = self._indices_to_lps(bone_idx)
        normal = result.upper_endplate_normal
        normal = None if normal is None else np.asarray(normal, dtype=np.float64)
        direction = np.asarray(self._mask_image.GetDirection(), dtype=np.float64).reshape(3, 3)
        to_index = np.linalg.inv(direction.T) / np.asarray(self._spacing, dtype=np.float64)
        origin = np.asarray(self._origin, dtype=np.float64)
        # Half the finest spacing, so a one-voxel gap cannot fall between samples.
        step = 0.5 * float(min(self._spacing))
        steps = np.arange(0.0, self.S1_MAX_CORRIDOR_MM, step)
        trim = int(round(self.S1_END_TRIM_MM / step))
        lo, hi = bone_idx.min(axis=0), bone_idx.max(axis=0) + 1
        # One background voxel all round: EDT treats the array edge as bone.
        crop = np.pad(binary[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]], 1)
        lo_zyx = lo - 1
        clearance_map = 2.0 * ndi.distance_transform_edt(
            crop, sampling=tuple(float(v) for v in np.asarray(self._spacing)[::-1]),
        )

        def corridor(target: np.ndarray, anterior: np.ndarray) -> Tuple[float, np.ndarray]:
            """Return the unbroken run length and its core clearance samples."""
            ijk = np.rint((target - steps[:, None] * anterior - origin) @ to_index).astype(int)
            zyx = ijk[:, ::-1] - lo_zyx
            inside = np.all((zyx >= 0) & (zyx < crop.shape), axis=1)
            width = np.zeros(len(steps))
            width[inside] = clearance_map[zyx[inside, 0], zyx[inside, 1], zyx[inside, 2]]
            miss = np.flatnonzero(width <= 0.0)
            run = int(miss[0]) if miss.size else len(steps)
            # The ends sit on the anterior and dorsal cortex, thin by definition.
            core = width[trim:max(run - trim, 0)]
            return float(steps[run - 1]) if run else 0.0, core

        low, high = self.S1_CORRIDOR_CONVERGENCE_RANGE_DEG
        height_band = max(2.0, self._spacing[2])
        for side in ("left", "right"):
            if self._recorded_center(result, side) is None:
                continue  # a side no search found stays missing
            sign = 1.0 if side == "left" else -1.0  # patient left is +X
            targets = []
            for lateral in (0.0, 3.0, 6.0):
                x = body[0] + sign * lateral
                column = points[np.abs(points[:, 0] - x) <= self.S1_TARGET_X_BAND_MM]
                for dz in np.arange(-4.0, 8.1, 2.0):
                    z = body[2] + dz
                    near = column[np.abs(column[:, 2] - z) <= height_band]
                    if near.size:
                        front_y = float(near[:, 1].min())
                        targets.append(np.array([x, front_y + self.S1_TARGET_INSET_MM, z]))

            best = None
            for angle in np.arange(low, high + 1e-6, 2.5):
                anterior = np.array([-sign * math.tan(math.radians(angle)), -1.0, 0.0])
                if normal is not None and abs(normal[2]) > 1e-6:
                    anterior[2] = -(normal[0] * anterior[0] + normal[1] * anterior[1]) / normal[2]
                    if abs(anterior[2]) > math.hypot(anterior[0], anterior[1]):
                        anterior[2] = 0.0  # endplate too steep to trust: stay axial
                anterior /= np.linalg.norm(anterior)
                for target in targets:
                    run, core = corridor(target, anterior)
                    if run < self.S1_MIN_CORRIDOR_MM or not core.size:
                        continue
                    key = (float(core.min()), run, -abs(angle - 30.0))
                    if best is None or key > best[0]:
                        best = (key, target, anterior, core)
            if best is None:
                continue
            (minimum, run, _), target, anterior, core = best
            setattr(result, f"{side}_pedicle_center", target - anterior * (0.7 * run))
            setattr(result, f"{side}_pedicle_width", float(np.percentile(core, 25)))
            setattr(result, f"{side}_width_lower_bound_mm", minimum)
            # The isthmus width belonged to the old centre; do not recheck with it.
            result.legacy_pedicle_widths.pop(side, None)
            setattr(result, f"{side}_pedicle_axis", -anterior)

    @staticmethod
    def _body_centre_axis(
        isthmus_center_lps: np.ndarray,
        body_center_lps: Optional[np.ndarray],
    ) -> np.ndarray:
        """Body centre -> isthmus, as a posterior-oriented unit vector.

        The direction every path falls back on when its own fit is too short,
        too lateral or too steep to trust: it cannot be more than a rough
        estimate of the corridor, but it always points into the pedicle from
        in front of it.  Degenerates to ``+Y`` when there is no body centre or
        the isthmus sits on top of it.
        """
        if body_center_lps is None:
            return np.array([0.0, 1.0, 0.0])
        direction = (
            np.asarray(isthmus_center_lps, dtype=np.float64)
            - np.asarray(body_center_lps, dtype=np.float64)
        )
        norm = float(np.linalg.norm(direction))
        if norm <= 1e-9:
            return np.array([0.0, 1.0, 0.0])
        direction = direction / norm
        return -direction if direction[1] < 0 else direction

    def analyze_all(
        self, labels: Optional[List[int]] = None
    ) -> List[PedicleAnalysisResult]:
        """Analyze pedicles for all (or selected) vertebrae.

        Parameters
        ----------
        labels : list of int, optional
            Restrict analysis to the specified label ids.  When *None*,
            all vertebrae present in the mask are analyzed.
        """
        vertebrae = self.get_available_vertebrae()

        if labels is not None:
            label_set = set(labels)
            vertebrae = [v for v in vertebrae if v.label in label_set]

        results: List[PedicleAnalysisResult] = []
        for v in vertebrae:
            try:
                results.append(self.analyze_pedicle(v))
            except Exception as exc:  # noqa: BLE001
                logger.warning("Pedicle analysis failed for %s: %s", v.name, exc)
                failed = PedicleAnalysisResult(vertebra=v)
                failed.warnings.append(f"Analysis error: {exc}")
                results.append(failed)

        return results

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _compute_pedicle_axis(self, voxels_zyx: np.ndarray) -> np.ndarray:
        """Compute pedicle axis direction from voxel coordinates via PCA.

        Returns the first principal component as a unit vector in LPS
        coordinates.
        """
        # Convert index-space voxels to physical coordinates.
        n = voxels_zyx.shape[0]
        if n < 2:
            return np.array([1.0, 0.0, 0.0])

        # Sub-sample for efficiency when there are many voxels.
        max_samples = 2000
        if n > max_samples:
            rng = np.random.default_rng(42)
            idx = rng.choice(n, max_samples, replace=False)
            voxels_zyx = voxels_zyx[idx]

        pts = np.array(
            [
                self._ijk_to_lps(int(row[2]), int(row[1]), int(row[0]))
                for row in voxels_zyx
            ]
        )  # (N, 3)

        # Centre the points.
        centred = pts - pts.mean(axis=0)

        # PCA via SVD.
        _, _, vh = np.linalg.svd(centred, full_matrices=False)
        axis = vh[0]  # first principal component

        # Normalise (should already be unit, but be safe).
        norm = np.linalg.norm(axis)
        if norm < 1e-12:
            return np.array([1.0, 0.0, 0.0])
        return axis / norm

    @staticmethod
    def _measure_pedicle_width(
        isthmus_voxels_zyx: np.ndarray,
        voxel_area_mm2: float,
    ) -> float:
        """Estimate minimum transverse pedicle width at the isthmus.

        Uses a simple approach: take the 2-D cross-section of the
        pedicle in the isthmus slice, compute its area, and approximate
        the width as ``area / height`` where height is the bounding-box
        extent in the y (AP) direction.  Falls back to
        ``sqrt(area)`` when the extent is degenerate.
        """
        if isthmus_voxels_zyx.shape[0] == 0:
            return 0.0

        yx = isthmus_voxels_zyx[:, 1:]  # (N, 2) y, x
        area_mm2 = float(yx.shape[0]) * voxel_area_mm2

        y_extent = float(yx[:, 0].max() - yx[:, 0].min() + 1)
        x_extent = float(yx[:, 1].max() - yx[:, 1].min() + 1)

        if y_extent <= 0 or x_extent <= 0:
            return float(np.sqrt(area_mm2))

        # Width is the shorter bounding-box dimension in physical units.
        # This approximates the minimum transverse pedicle width.
        width_candidates = [
            area_mm2 / (y_extent * np.sqrt(voxel_area_mm2)),
            area_mm2 / (x_extent * np.sqrt(voxel_area_mm2)),
        ]
        return min(width_candidates)

    def _estimate_body_center(
        self, binary: np.ndarray, indices_zyx: np.ndarray
    ) -> Optional[np.ndarray]:
        """Estimate the vertebral body centre (anterior 2/3).

        In LPS, the **P** direction corresponds to +Y.  The vertebral
        body is *anterior* (lower Y in LPS / lower y-index for standard
        orientation).  We take the anterior 2/3 of the y-range and
        compute the centroid.
        """
        if indices_zyx.shape[0] == 0:
            return None

        y_vals = indices_zyx[:, 1]
        y_min, y_max = int(y_vals.min()), int(y_vals.max())
        y_range = y_max - y_min
        if y_range == 0:
            return self._indices_centroid_lps(indices_zyx)

        # Anterior 2/3 — lower y-indices.
        y_cutoff = y_min + int(round(y_range * 2.0 / 3.0))
        anterior_mask = indices_zyx[:, 1] <= y_cutoff
        anterior_voxels = indices_zyx[anterior_mask]

        if anterior_voxels.shape[0] == 0:
            return self._indices_centroid_lps(indices_zyx)

        return self._indices_centroid_lps(anterior_voxels)

    def _estimate_upper_endplate_normal(
        self,
        indices_zyx: np.ndarray,
        body_center: np.ndarray,
    ) -> Tuple[Optional[np.ndarray], Optional[float]]:
        """Fit the superior anterior-body envelope as an LPS plane.

        Returns ``(normal, rmse_mm)``.  ``rmse_mm`` is the RMS residual of the
        final fit over the samples it retained, so it describes the plane that
        was actually returned rather than the first, outlier-polluted pass.
        Both are ``None`` when no plane could be fitted at all -- a missing fit
        is not a perfect one.
        """
        if indices_zyx.shape[0] < 12:
            return None, None

        points = self._indices_to_lps(indices_zyx)
        extents = np.ptp(points, axis=0)
        if extents[0] < 4.0 or extents[1] < 4.0 or extents[2] < 2.0:
            return None, None

        body_mask = (
            (points[:, 1] <= body_center[1] + 0.15 * extents[1])
            & (np.abs(points[:, 0] - body_center[0]) <= 0.45 * extents[0])
        )
        body_points = points[body_mask]
        if body_points.shape[0] < 12:
            return None, None

        grid_size = max(2.0, 2.0 * min(self._spacing[0], self._spacing[1]))
        grid_cells = np.floor(body_points[:, :2] / grid_size).astype(np.int64)
        _, inverse = np.unique(grid_cells, axis=0, return_inverse=True)
        envelope = []
        for cell_index in range(int(inverse.max()) + 1):
            cell_points = body_points[inverse == cell_index]
            envelope.append(cell_points[int(np.argmax(cell_points[:, 2]))])
        samples = np.asarray(envelope, dtype=np.float64)
        if samples.shape[0] < 6:
            return None, None

        retained = np.ones(samples.shape[0], dtype=bool)
        coefficients = None
        for _ in range(3):
            fit_points = samples[retained]
            if fit_points.shape[0] < 6:
                return None, None
            design = np.column_stack(
                [fit_points[:, 0], fit_points[:, 1], np.ones(fit_points.shape[0])]
            )
            coefficients, *_ = np.linalg.lstsq(
                design,
                fit_points[:, 2],
                rcond=None,
            )
            predicted = (
                samples[:, 0] * coefficients[0]
                + samples[:, 1] * coefficients[1]
                + coefficients[2]
            )
            residuals = np.abs(samples[:, 2] - predicted)
            median = float(np.median(residuals[retained]))
            mad = float(np.median(np.abs(residuals[retained] - median)))
            threshold = max(1.5 * self._spacing[2], median + 3.0 * 1.4826 * mad)
            updated = residuals <= threshold
            if updated.sum() < 6 or np.array_equal(updated, retained):
                break
            retained = updated

        if coefficients is None:
            return None, None
        predicted = (
            samples[:, 0] * coefficients[0]
            + samples[:, 1] * coefficients[1]
            + coefficients[2]
        )
        residuals = samples[:, 2] - predicted
        rmse = float(np.sqrt(np.mean(residuals[retained] ** 2)))
        normal = np.array(
            [-coefficients[0], -coefficients[1], 1.0],
            dtype=np.float64,
        )
        norm = float(np.linalg.norm(normal))
        if norm <= 1e-9:
            return None, None
        normal /= norm
        if normal[2] < 0.0:
            normal = -normal
        return normal, rmse
