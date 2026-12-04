"""Mask-based Gertzbein-Robbins grading shared by the planner and manual tool."""

from __future__ import annotations

import math
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import SimpleITK as sitk
from scipy import ndimage as ndi

from .screw_geometry import unit_trajectory

Point3 = Sequence[float]

#: LPS axis-aligned direction matrix. ``dicom_loader.normalize_orientation``
#: guarantees it for every volume the app loads, and the vectorised index
#: transform below relies on it (a point maps to an index by origin/spacing
#: alone, with no rotation).
_IDENTITY_DIRECTION = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)


#: Ceiling on the number of cylinder samples ``evaluate_batch`` materialises in
#: one pass. Larger batches are split into candidate chunks so that peak memory
#: stays bounded no matter how many candidates an optimiser throws at it.
MAX_BATCH_SAMPLE_POINTS = 2_000_000

#: Shortest candidate ``evaluate_batch`` will rank. A shorter trajectory has no
#: well-defined direction, so its cylinder collapses towards a single point that
#: sits comfortably inside the vertebra and scores as a flawless screw — the one
#: thing an optimiser must never be handed. Such candidates are reported as
#: unrankable instead (see :meth:`ScrewGrader.evaluate_batch`).
MIN_BATCH_CANDIDATE_LENGTH_MM = 1.0

#: Length of the cortical entry (mm): how far past the point where a screw's
#: axis first enters the vertebra breach grading begins, when a caller asks for
#: it with ``entry_zone_mm``.
#:
#: A screw whose head sits on the dorsal cortex -- where a surgeon actually
#: starts the drill, at the junction of the transverse process and the superior
#: articular process -- is half outside the bone at that very point: its
#: cylinder straddles the surface it is entering.  Graded from the head, such a
#: screw reads as a breach of up to its own radius; on the sample study 11 of
#: 12 re-seated screws graded B or C for nothing but the cortex they were
#: drilled through.  The Gertzbein-Robbins classification grades the *pedicle*
#: wall, not the entry cortex, so that first stretch of bone is left out.
#:
#: Three millimetres covers the straddle for the catalogue's screws entering
#: the cortex at the angles the planner produces.  It is measured from where the
#: *axis* enters bone, not from the head, so a head placed proud of the bone
#: skips its airborne stretch as well, and a head buried in bone still has only
#: its first 3 mm treated leniently -- far short of the pedicle isthmus, where a
#: medial breach would matter.
ENTRY_ZONE_MM = 3.0

#: Cosine of the half-angle of the cone that owns a radial sample.  A sample
#: within 60 degrees of the medial direction is medial, one within 60 degrees of
#: its negation is lateral, and the rest are craniocaudal -- so with the default
#: eight radial samples the ring splits roughly 3 / 3 / 2 and no sample is
#: counted twice.
MEDIAL_CONE_COS = 0.5

#: Exclusive upper breach (mm) of each Gertzbein-Robbins grade past A, as
#: :meth:`ScrewGrader.grade_from_breach` applies them: grade A is no breach at
#: all, B is ``0 < breach < 2``, C ``2 <= breach < 4``, D ``4 <= breach < 6``.
BREACH_GRADE_LIMITS_MM = {"B": 2.0, "C": 4.0, "D": 6.0}

#: HU ``evaluate_batch`` reports for a candidate that has CT samples but none
#: inside the graded vertebra.  Air: finite, so a batch of them never reads as
#: "no CT loaded", and below every density normalisation's floor, so such a
#: candidate ranks worst on density rather than looking dense or vanishing.
NO_BONE_HU = -1000.0

#: HU bin edges of :meth:`ScrewGrader.surface_hu_distribution`: below the low
#: edge, from it up to the high edge, and at or above the high edge.  The bins
#: of the Slicer pedicle-screw training module (soft / low / high density).
#: They describe sampled CT numbers, not a tissue classification.
SURFACE_HU_LOW = 130.0
SURFACE_HU_HIGH = 250.0

#: Grid-equality tolerances used by :meth:`ScrewGrader.grids_match`.
#:
#: An origin is compared against a *fraction of a voxel* rather than an absolute
#: millimetre count: NIfTI stores the origin as float32, so a CT whose table
#: position puts |z| past 2048 mm round-trips through a saved mask with up to
#: 1.22e-4 mm of drift — real misalignment starts far above that, and a fixed
#: absolute tolerance either rejects the round-trip or accepts a shifted grid on
#: a fine volume.  Spacing is relative for the same reason; the direction cosines
#: are already dimensionless.
GRID_ORIGIN_VOXEL_FRACTION = 0.01
GRID_SPACING_RTOL = 1e-3
GRID_DIRECTION_ATOL = 1e-3


def resample_mask_to_ct(mask_image: sitk.Image, ct_image: sitk.Image) -> sitk.Image:
    """``mask_image`` resampled onto ``ct_image``'s grid, nearest neighbour.

    Labels are categorical, so the interpolation must never blend them, and
    voxels the mask does not reach become background (0).  The pixel type is
    preserved so the result is still a label map.
    """
    return sitk.Resample(
        mask_image,
        ct_image,
        sitk.Transform(),
        sitk.sitkNearestNeighbor,
        0,
        mask_image.GetPixelID(),
    )


@dataclass
class BatchResult:
    """Per-candidate measurements from :meth:`ScrewGrader.evaluate_batch`.

    Every array is ``(C,)`` and indexed by candidate. ``min_wall_mm`` is 0 for a
    candidate that breaches.  The HU arrays come from the samples inside the
    graded label only, exactly as :meth:`ScrewGrader.grade` takes them; they
    are :data:`NO_BONE_HU` for a candidate with no such sample, and ``NaN`` for
    every candidate when there is no CT and for a candidate too short to rank.

    The four directional arrays split that single ``breach_mm`` by where the
    screw left the vertebra: toward the midline, away from it, or above/below.
    They are only meaningful when the caller said which side of the spine the
    pedicle is on, so a batch graded without a ``side`` leaves them unset and
    they mirror ``breach_mm``/``min_wall_mm`` -- an undirected batch therefore
    reads exactly as it did before the split existed.
    """

    breach_mm: np.ndarray
    min_wall_mm: np.ndarray
    mean_hu: np.ndarray
    min_hu: np.ndarray
    medial_breach_mm: Optional[np.ndarray] = None
    lateral_breach_mm: Optional[np.ndarray] = None
    craniocaudal_breach_mm: Optional[np.ndarray] = None
    medial_wall_mm: Optional[np.ndarray] = None

    def __post_init__(self) -> None:
        for name in ("medial_breach_mm", "lateral_breach_mm", "craniocaudal_breach_mm"):
            if getattr(self, name) is None:
                setattr(self, name, self.breach_mm)
        if self.medial_wall_mm is None:
            self.medial_wall_mm = self.min_wall_mm


@dataclass
class SurfaceHuDistribution:
    """Share (%) of screw-surface samples in each :data:`SURFACE_HU_LOW` /
    :data:`SURFACE_HU_HIGH` bin, and how many CT samples they come from."""

    low_pct: float
    mid_pct: float
    high_pct: float
    samples: int
    #: Share of the surface samples that fell inside the CT; below 100 the
    #: shares above describe only part of the screw.
    coverage_pct: float = 100.0


@dataclass
class GradeResult:
    grade: str
    breach_mm: float
    min_wall_mm: float
    label: int
    mean_hu: Optional[float]
    min_hu: Optional[float]
    #: The cylinder sample that breached furthest, and the centreline point it
    #: belongs to (LPS mm). Both ``None`` when the screw is contained.
    breach_point_lps: Optional[Tuple[float, float, float]] = None
    #: The vertebra's nearest point to ``breach_point_lps``, so the offset
    #: between them is the direction the screw left the bone in -- along the
    #: axis for a tip breach, which the centreline point can never show.
    breach_surface_lps: Optional[Tuple[float, float, float]] = None
    #: Directional split of ``breach_mm``, and the wall left on the medial side.
    #: Unset without a ``side``, in which case they mirror the undirected pair.
    medial_breach_mm: Optional[float] = None
    lateral_breach_mm: Optional[float] = None
    craniocaudal_breach_mm: Optional[float] = None
    medial_wall_mm: Optional[float] = None

    def __post_init__(self) -> None:
        for name in ("medial_breach_mm", "lateral_breach_mm", "craniocaudal_breach_mm"):
            if getattr(self, name) is None:
                setattr(self, name, self.breach_mm)
        if self.medial_wall_mm is None:
            self.medial_wall_mm = self.min_wall_mm


class _DistanceMaps:
    """Cropped distance maps for one label (all values in mm)."""

    def __init__(self, outside: np.ndarray, inside: np.ndarray, crop_min_zyx: np.ndarray):
        self.outside = outside      # distance to nearest label voxel (0 inside)
        self.inside = inside        # distance to nearest non-label voxel (0 outside)
        self.crop_min = crop_min_zyx
        self.shape = np.asarray(outside.shape)


@dataclass
class _GradeCache:
    single: Dict[Tuple, Optional[GradeResult]] = field(default_factory=dict)
    batch: Dict[Tuple, Dict[bytes, bytes]] = field(default_factory=dict)


class ScrewGrader:
    """Grade a screw trajectory against a segmentation mask via distance maps.

    Distances are measured between voxel centres of the discretised mask, so a
    reported breach or wall distance carries up to about half a voxel of
    optimistic bias with respect to the underlying anatomical surface.

    ``ct_image``, when given, is sampled with the mask's own index transform and
    must therefore lie on the same grid as ``mask_image``.

    ``mask_image`` must have an identity direction matrix (LPS axis-aligned);
    ``dicom_loader.normalize_orientation`` produces one for every loaded volume.
    """

    def __init__(
        self,
        mask_image: sitk.Image,
        ct_image: Optional[sitk.Image] = None,
        sample_step_mm: float = 0.5,
        radial_samples: int = 8,
        crop_margin_mm: float = 12.0,
    ) -> None:
        if not np.allclose(mask_image.GetDirection(), _IDENTITY_DIRECTION, atol=1e-6):
            raise ValueError(
                "mask_image must have an identity (LPS axis-aligned) direction matrix; "
                f"got {tuple(float(v) for v in mask_image.GetDirection())}"
            )
        self._mask = mask_image
        self._mask_array = sitk.GetArrayFromImage(mask_image)  # (z, y, x)
        self._ct = ct_image
        if self._ct is not None:
            self._require_same_grid(mask_image, self._ct)
        self._ct_array = sitk.GetArrayFromImage(self._ct) if self._ct is not None else None
        self._step = float(sample_step_mm)
        self._radial = int(radial_samples)
        self._crop_margin = float(crop_margin_mm)
        sx, sy, sz = mask_image.GetSpacing()
        self._sampling_zyx = (float(sz), float(sy), float(sx))
        self._origin = np.asarray(mask_image.GetOrigin(), dtype=np.float64)      # x, y, z
        self._spacing = np.asarray(mask_image.GetSpacing(), dtype=np.float64)    # x, y, z
        self._size = np.asarray(mask_image.GetSize(), dtype=np.int64)            # x, y, z
        self._maps: Dict[int, Optional[_DistanceMaps]] = {}
        self._present: Dict[int, bool] = {}
        self._grade_cache: ContextVar[Optional[_GradeCache]] = ContextVar(
            "grade_cache", default=None,
        )

    @contextmanager
    def cache_grades(self) -> Iterator[None]:
        """Reuse exact grades for the duration of one side's search."""
        token = self._grade_cache.set(_GradeCache())
        try:
            yield
        finally:
            self._grade_cache.reset(token)

    @property
    def crop_margin_mm(self) -> float:
        return self._crop_margin

    # ------------------------------------------------------------------ access
    def mask_image(self) -> sitk.Image:
        """The segmentation this grader was built from."""
        return self._mask

    def ct_image(self) -> Optional[sitk.Image]:
        """The CT this grader samples HU from, or ``None`` if it was built without one."""
        return self._ct

    def label_array(self) -> np.ndarray:
        """The segmentation as a read-only ``(z, y, x)`` array."""
        view = self._mask_array.view()
        view.flags.writeable = False
        return view

    def has_label(self, label: int) -> bool:
        """Whether ``label`` appears anywhere in the segmentation.

        Cached per label, on the same assumption the distance-map cache makes:
        a grader's mask never changes, so a new segmentation means a new
        grader.  Callers on the drag path ask this once per frame, and the
        answer is otherwise a full-volume scan every time.
        """
        key = int(label)
        present = self._present.get(key)
        if present is None:
            present = bool((self._mask_array == key).any())
            self._present[key] = present
        return present

    # ------------------------------------------------------------------ labels
    def detect_label(self, entry: Point3, target: Point3) -> Optional[int]:
        from .pedicle_analyzer import VERTEBRA_LABELS  # local import: avoids cycle

        points = np.asarray(self._centreline(entry, target), dtype=np.float64)
        idx_zyx, inside = self._indices(points)
        sel = idx_zyx[inside]
        values = self._mask_array[sel[:, 0], sel[:, 1], sel[:, 2]]

        counts: Dict[int, int] = {}
        for raw in values:                       # ordered along the trajectory: ties keep the first label seen
            value = int(raw)
            if value in VERTEBRA_LABELS:
                counts[value] = counts.get(value, 0) + 1
        if not counts:
            return None
        return max(counts, key=counts.get)

    # ----------------------------------------------------------------- sampling
    def cylinder_points(self, entry: Point3, target: Point3, diameter_mm: float) -> np.ndarray:
        """Sample points filling the screw cylinder, as an ``(N, 3)`` LPS array.

        Points are ordered by centreline step; each step contributes its centre
        followed by ``radial_samples`` points one radius out, perpendicular to
        the trajectory. A degenerate (zero-length) trajectory has no defined
        perpendicular plane, so only the centreline points are returned.
        """
        centres = np.asarray(self._centreline(entry, target), dtype=np.float64)
        direction = np.asarray(unit_trajectory(entry, target), dtype=np.float64)
        if not direction.any():
            return centres
        offsets = np.asarray(
            self._radial_offsets(direction, float(diameter_mm) / 2.0), dtype=np.float64
        ).reshape(-1, 3)
        if offsets.shape[0] == 0:
            return centres
        samples = np.empty((centres.shape[0], offsets.shape[0] + 1, 3), dtype=np.float64)
        samples[:, 0, :] = centres
        samples[:, 1:, :] = centres[:, None, :] + offsets[None, :, :]
        return samples.reshape(-1, 3)

    def hu_at_points(self, points: np.ndarray) -> np.ndarray:
        """HU at each ``(N, 3)`` LPS point; ``NaN`` where there is no CT value."""
        pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        values = np.full(pts.shape[0], np.nan, dtype=np.float64)
        if self._ct_array is None or pts.shape[0] == 0:
            return values
        idx_zyx, inside = self._indices(pts)
        sel = idx_zyx[inside]
        values[inside] = self._ct_array[sel[:, 0], sel[:, 1], sel[:, 2]]
        return values

    def _hu_in_label(self, idx_zyx: np.ndarray, inside: np.ndarray, label: int) -> np.ndarray:
        """HU at each indexed point that lies in ``label``; ``NaN`` everywhere else.

        The one rule :meth:`grade` and :meth:`evaluate_batch` both take HU by --
        voxels of the graded vertebra only, like ``bone_quality``'s trajectory
        figure -- so soft tissue and CSF drag neither down and the two cannot
        drift apart.  All ``NaN`` without a CT.
        """
        values = np.full(inside.shape[0], np.nan, dtype=np.float64)
        if self._ct_array is None:
            return values
        rows = np.flatnonzero(inside)
        sel = idx_zyx[rows]
        rows = rows[self._mask_array[sel[:, 0], sel[:, 1], sel[:, 2]] == label]
        sel = idx_zyx[rows]
        values[rows] = self._ct_array[sel[:, 0], sel[:, 1], sel[:, 2]]
        return values

    def surface_hu_distribution(
        self, entry: Point3, target: Point3, diameter_mm: float, label: int
    ) -> Optional[SurfaceHuDistribution]:
        """Raw CT HU at the screw's surface, binned (see :data:`SURFACE_HU_LOW`).

        Samples are the radial ring of :meth:`cylinder_points` -- the
        centreline is inside the screw, not against it -- from the graded start
        (:meth:`graded_starts`: the cortical entry plus :data:`ENTRY_ZONE_MM`)
        to the tip.  Unlike the trajectory HU, samples outside ``label`` count:
        soft tissue or canal against the thread is what this is meant to show.
        Each sample takes its nearest voxel, so the shares are of samples, not
        of surface area.  ``None`` without a CT, for a degenerate axis or
        diameter, or when no sample falls inside the CT.
        """
        diameter_mm = float(diameter_mm)
        if self._ct_array is None or not (math.isfinite(diameter_mm) and diameter_mm > 0.0):
            return None
        if not np.asarray(unit_trajectory(entry, target), dtype=np.float64).any():
            return None
        start = self.graded_starts(
            np.asarray(entry, dtype=np.float64)[None, :],
            np.asarray(target, dtype=np.float64)[None, :],
            label,
        )[0]
        points = self.cylinder_points(start, target, diameter_mm)
        stations = len(self._centreline(start, target))
        per_station = points.shape[0] // max(stations, 1)
        if per_station < 2:
            return None
        ring = points.reshape(stations, per_station, 3)[:, 1:, :].reshape(-1, 3)
        hu = self.hu_at_points(ring)
        attempted = hu.size
        hu = hu[np.isfinite(hu)]
        if hu.size == 0:
            return None
        low = float(np.mean(hu < SURFACE_HU_LOW) * 100.0)
        high = float(np.mean(hu >= SURFACE_HU_HIGH) * 100.0)
        return SurfaceHuDistribution(
            low, 100.0 - low - high, high, int(hu.size), 100.0 * hu.size / attempted
        )

    def distances_at_points(self, points: np.ndarray, label: int) -> Tuple[np.ndarray, np.ndarray]:
        """Distances (mm) from each ``(N, 3)`` LPS point to ``label``.

        Returns ``(d_out, d_in)``: distance to the nearest voxel of the label
        (0 inside it) and, for points inside, the distance to the nearest voxel
        outside it (0 elsewhere). Points beyond the label's cropped
        neighbourhood — and every point when the label is absent from the mask —
        score ``crop_margin_mm`` outside and 0 mm inside.
        """
        pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        maps = self._maps_for(int(label))
        if maps is None:
            return (
                np.full(pts.shape[0], self._crop_margin, dtype=np.float64),
                np.zeros(pts.shape[0], dtype=np.float64),
            )
        idx_zyx, inside = self._indices(pts)
        return self._lookup(maps, idx_zyx, inside)

    # ------------------------------------------------------------------ grading
    def grade(
        self,
        entry: Point3,
        target: Point3,
        diameter_mm: float,
        label: Optional[int] = None,
        side: Optional[str] = None,
        entry_zone_mm: float = 0.0,
    ) -> Optional[GradeResult]:
        """Grade one screw against ``label``.

        ``entry_zone_mm`` leaves that much of the shaft past the point where its
        axis first enters the vertebra out of every figure this returns (see
        :data:`ENTRY_ZONE_MM`).  Pass :data:`ENTRY_ZONE_MM` when grading a whole
        screw from its head; leave it at 0 for a segment that starts inside the
        bone, such as the planner's tip test.
        """
        cache = self._grade_cache.get()
        if cache is None:
            return self._grade(entry, target, diameter_mm, label, side, entry_zone_mm)
        key = (
            np.asarray(entry, dtype=np.float64).tobytes(),
            np.asarray(target, dtype=np.float64).tobytes(),
            diameter_mm, label, side, entry_zone_mm,
        )
        if key not in cache.single:
            cache.single[key] = self._grade(entry, target, diameter_mm, label, side, entry_zone_mm)
        return cache.single[key]

    def _grade(
        self, entry: Point3, target: Point3, diameter_mm: float,
        label: Optional[int], side: Optional[str], entry_zone_mm: float,
    ) -> Optional[GradeResult]:
        self._validate_side(side)
        if label is None:
            label = self.detect_label(entry, target)
        if label is None:
            return None
        maps = self._maps_for(label)
        if maps is None:
            return None

        if not np.asarray(unit_trajectory(entry, target), dtype=np.float64).any():
            return None
        if entry_zone_mm > 0.0:
            entry = tuple(
                float(v)
                for v in self.graded_starts(
                    np.asarray(entry, dtype=np.float64)[None, :],
                    np.asarray(target, dtype=np.float64)[None, :],
                    label,
                    entry_zone_mm,
                )[0]
            )

        points = self.cylinder_points(entry, target, diameter_mm)
        idx_zyx, inside = self._indices(points)
        d_out, d_in = self._lookup(maps, idx_zyx, inside)

        breach = float(d_out.max()) if d_out.size else 0.0
        breach_point: Optional[Tuple[float, float, float]] = None
        breach_centre: Optional[Tuple[float, float, float]] = None
        breach_surface: Optional[Tuple[float, float, float]] = None
        if breach > 0.0:
            # ``cylinder_points`` emits a fixed-size block per centreline step,
            # so integer division recovers the step the worst sample came from.
            centres = np.asarray(self._centreline(entry, target), dtype=np.float64)
            per_step = max(1, points.shape[0] // centres.shape[0])
            worst = int(np.argmax(d_out))
            breach_point = tuple(float(v) for v in points[worst])
            breach_centre = tuple(float(v) for v in centres[worst // per_step])
            normal = self._outward_normal(maps, idx_zyx[worst]) if inside[worst] else None
            if normal is not None:
                surface = points[worst] - normal * breach
            elif not self._on_map(maps, idx_zyx[worst], inside[worst]):
                # Off the map (or off the CT) there is no gradient; the crop box
                # the vertebra sits in still says which way the sample left it.
                surface = self._clamp_to_crop(maps, points[worst])
            else:
                surface = np.asarray(breach_centre)
            breach_surface = tuple(float(v) for v in surface)

        on_surface = d_out == 0.0
        min_wall = float(d_in[on_surface].min()) if on_surface.any() else math.inf

        hu_samples = self._hu_in_label(idx_zyx, inside, label)
        hu_samples = hu_samples[np.isfinite(hu_samples)]

        if breach > 0.0:
            min_wall = 0.0
        if math.isinf(min_wall):
            min_wall = 0.0
        medial, lateral, craniocaudal, medial_wall = self._directional_grade(
            entry, target, diameter_mm, d_out, d_in, breach, min_wall, side
        )
        return GradeResult(
            grade=self.grade_from_breach(breach),
            breach_mm=float(breach),
            min_wall_mm=float(min_wall),
            label=int(label),
            mean_hu=float(np.mean(hu_samples)) if hu_samples.size else None,
            min_hu=float(np.min(hu_samples)) if hu_samples.size else None,
            breach_point_lps=breach_point,
            breach_surface_lps=breach_surface,
            medial_breach_mm=medial,
            lateral_breach_mm=lateral,
            craniocaudal_breach_mm=craniocaudal,
            medial_wall_mm=medial_wall,
        )

    def _directional_grade(
        self,
        entry: Point3,
        target: Point3,
        diameter_mm: float,
        d_out: np.ndarray,
        d_in: np.ndarray,
        breach: float,
        min_wall: float,
        side: Optional[str],
    ) -> Tuple[float, float, float, float]:
        """The four directional figures for one screw, from its own sample distances.

        ``cylinder_points`` emits a fixed block of ``1 + radial_samples`` points
        per centreline step, in the order :meth:`_radial_offsets` produced them,
        which is what makes reshaping the flat distance arrays back into that
        ring valid.  A cylinder that did not come out that way (a zero radial
        count, or a degenerate frame) falls back to the undirected numbers.
        """
        if side is None:
            return breach, breach, breach, min_wall
        direction = np.asarray(unit_trajectory(entry, target), dtype=np.float64)
        if not direction.any():
            # Same guard, same reason, as ``cylinder_points``: a zero-length
            # trajectory has no perpendicular plane, so ``_radial_offsets``
            # would normalise by a zero norm and hand back ``NaN`` offsets
            # whose membership test reads as "nothing is medial" -- a 0 mm
            # medial wall for a screw that never left the cortex.
            return breach, breach, breach, min_wall
        if self._radial > 0:
            offsets = np.asarray(
                self._radial_offsets(direction, float(diameter_mm) / 2.0),
                dtype=np.float64,
            ).reshape(1, -1, 3)
        else:
            offsets = np.zeros((1, 0, 3), dtype=np.float64)
        per_step = 1 + offsets.shape[1]
        if per_step <= 1 or d_out.size % per_step:
            return breach, breach, breach, min_wall
        membership, degenerate = self._sample_membership(
            direction[None, :], offsets, side
        )
        out_ring = d_out.reshape(-1, per_step)
        in_ring = d_in.reshape(-1, per_step)
        values = self._directional_reductions(
            out_ring.max(axis=0)[None, :],
            np.where(out_ring == 0.0, in_ring, np.inf).min(axis=0)[None, :],
            np.asarray([breach], dtype=np.float64),
            np.asarray([min_wall], dtype=np.float64),
            membership,
            degenerate,
        )
        medial, lateral, craniocaudal, medial_wall = values
        return (
            float(medial[0]),
            float(lateral[0]),
            float(craniocaudal[0]),
            float(medial_wall[0]),
        )

    def evaluate_batch(
        self,
        entries: np.ndarray,
        targets: np.ndarray,
        diameter_mm: float,
        label: int,
        side: Optional[str] = None,
        entry_zone_mm: float = 0.0,
        *,
        minimum_clearance_mm: Optional[float] = None,
    ) -> BatchResult:
        """Grade many candidate trajectories at once.

        ``entries`` and ``targets`` are ``(C, 3)`` LPS arrays. Every candidate is
        sampled with the same number of centreline steps, taken from the longest
        candidate, so a short candidate is sampled more finely than
        :meth:`grade` would sample it; because the reductions are a max and a
        min, the extra samples can only refine the answer, and the two agree to
        within roughly the sampling step. Unlike :meth:`grade` this never
        returns ``None``: a candidate whose samples all miss the label's cropped
        neighbourhood simply scores ``crop_margin_mm`` of breach.

        Mean and min HU are taken from the samples inside ``label`` only, as in
        :meth:`grade`, so soft tissue, fat or CSF along a cylinder never lowers a
        candidate's density.  A candidate with none of its samples inside the
        label reports :data:`NO_BONE_HU` for both -- the worst density, never
        ``NaN`` -- since there is a CT and it measured no bone.

        A candidate shorter than ``MIN_BATCH_CANDIDATE_LENGTH_MM`` is unrankable
        and is reported as the worst possible screw — ``crop_margin_mm`` of
        breach, no wall, ``NaN`` HU — rather than as the flawless one its
        collapsed cylinder would otherwise measure as.

        ``side`` (``"left"``/``"right"``) additionally splits each candidate's
        breach into medial, lateral and craniocaudal components and measures the
        wall left on the medial side; without it those four fields mirror
        ``breach_mm``/``min_wall_mm``.

        ``entry_zone_mm`` behaves exactly as in :meth:`grade`, per candidate.

        With ``minimum_clearance_mm``, rows that fail strict containment or the
        clearance on an exact subset of the sample grid may be marked as
        rejected (infinite breach). Every surviving row retains its full grade.
        """
        self._validate_side(side)
        starts = np.asarray(entries, dtype=np.float64).reshape(-1, 3)
        ends = np.asarray(targets, dtype=np.float64).reshape(-1, 3)
        if starts.shape != ends.shape:
            raise ValueError(
                f"entries and targets must have the same shape; got {starts.shape} and {ends.shape}"
            )
        count = starts.shape[0]
        if count == 0:
            return BatchResult(*(np.empty(0, dtype=np.float64) for _ in range(8)))
        if entry_zone_mm > 0.0:
            starts = self.graded_starts(starts, ends, label, entry_zone_mm)

        deltas = ends - starts
        lengths = np.linalg.norm(deltas, axis=1)
        n_samples = int(math.ceil(float(lengths.max()) / self._step)) + 1
        cache = self._grade_cache.get()
        if cache is None:
            measurements = self._batch_measurements(
                starts, deltas, lengths, diameter_mm, label, side, n_samples, minimum_clearance_mm,
            )
        else:
            # Sampling a subset must keep the original batch's grid, which
            # depends on the longest candidate after the cortical entry shift.
            rows = cache.batch.setdefault((diameter_mm, label, side, n_samples, minimum_clearance_mm), {})
            measurements = self._cached_batch_measurements(
                rows, starts, deltas, lengths, diameter_mm, label, side, n_samples, minimum_clearance_mm,
            )
        result = BatchResult(*measurements)

        unrankable = lengths < MIN_BATCH_CANDIDATE_LENGTH_MM
        if unrankable.any():
            for name in (
                "breach_mm", "medial_breach_mm", "lateral_breach_mm",
                "craniocaudal_breach_mm",
            ):
                getattr(result, name)[unrankable] = self._crop_margin
            for name in ("min_wall_mm", "medial_wall_mm"):
                getattr(result, name)[unrankable] = 0.0
            result.mean_hu[unrankable] = np.nan
            result.min_hu[unrankable] = np.nan
        return result

    def _cached_batch_measurements(
        self, rows: Dict[bytes, bytes], starts: np.ndarray, deltas: np.ndarray,
        lengths: np.ndarray, diameter_mm: float, label: int, side: Optional[str],
        n_samples: int, minimum_clearance_mm: Optional[float],
    ) -> Tuple[np.ndarray, ...]:
        keys = [row.tobytes() for row in np.column_stack((starts, deltas))]
        missing = [i for i, key in enumerate(keys) if key not in rows]
        if missing:
            measurements = self._batch_measurements(
                starts[missing], deltas[missing], lengths[missing],
                diameter_mm, label, side, n_samples, minimum_clearance_mm,
            )
            for index, row in zip(missing, np.column_stack(measurements), strict=True):
                rows[keys[index]] = row.tobytes()
            if len(missing) == len(keys):
                return measurements
        packed = b"".join(rows[key] for key in keys)
        return tuple(np.frombuffer(packed, dtype=np.float64).reshape(len(keys), -1).T.copy())

    def _batch_measurements(
        self, starts: np.ndarray, deltas: np.ndarray, lengths: np.ndarray,
        diameter_mm: float, label: int, side: Optional[str], n_samples: int,
        minimum_clearance_mm: Optional[float] = None,
    ) -> Tuple[np.ndarray, ...]:
        count = len(starts)
        per_step = 1 + max(0, self._radial)

        # Unit trajectories, with degenerate (zero-length) candidates left at
        # zero so the frame construction stays branch-free; whatever they sample
        # is discarded by the unrankable override below.
        directions = np.zeros_like(deltas)
        movable = lengths > 1e-12
        directions[movable] = deltas[movable] / lengths[movable, None]
        offsets = self._batch_radial_offsets(directions, float(diameter_mm) / 2.0)
        membership, degenerate = self._sample_membership(directions, offsets, side)

        if minimum_clearance_mm is not None and n_samples > 6:
            fractions = np.linspace(0.0, 1.0, n_samples)[np.linspace(0, n_samples - 1, 6, dtype=int)]
            keep = np.empty(count, dtype=bool)
            chunk = max(1, MAX_BATCH_SAMPLE_POINTS // (len(fractions) * per_step))
            maps = self._maps_for(label)
            for lo in range(0, count, chunk):
                section = slice(lo, lo + chunk)
                points = self._batch_points(starts[section], deltas[section], offsets[section], fractions)
                indices, inside = self._indices(points.reshape(-1, 3))
                outside, wall = self._lookup(maps, indices, inside)
                good = (outside == 0.0) & (wall >= minimum_clearance_mm)
                keep[section] = good.reshape(-1, len(fractions) * per_step).all(axis=1)
            if not keep.all():
                hu = NO_BONE_HU if self._ct_array is not None else np.nan
                rejected = tuple(np.full(count, v) for v in (np.inf, 0., hu, hu, np.inf, np.inf, np.inf, 0.))
                if keep.any():
                    graded = self._grade_batch_chunks(
                        starts[keep], deltas[keep], offsets[keep], n_samples, label,
                        None if membership is None else membership[keep],
                        None if degenerate is None else degenerate[keep],
                    )
                    for field, values in zip(rejected, graded, strict=True):
                        field[keep] = values
                return rejected
        return self._grade_batch_chunks(starts, deltas, offsets, n_samples, label, membership, degenerate)

    def _grade_batch_chunks(
        self, starts: np.ndarray, deltas: np.ndarray, offsets: np.ndarray, n_samples: int,
        label: int, membership: Optional[np.ndarray], degenerate: Optional[np.ndarray],
    ) -> Tuple[np.ndarray, ...]:
        count = len(starts)
        per_step = 1 + offsets.shape[1]
        chunk = max(1, MAX_BATCH_SAMPLE_POINTS // (n_samples * per_step))
        parts: List[Tuple[np.ndarray, ...]] = [
            self._evaluate_slice(
                starts[lo:lo + chunk], deltas[lo:lo + chunk], offsets[lo:lo + chunk],
                n_samples, label,
                None if membership is None else membership[lo:lo + chunk],
                None if degenerate is None else degenerate[lo:lo + chunk],
            )
            for lo in range(0, count, chunk)
        ]
        return tuple(np.concatenate(values) for values in zip(*parts, strict=True))

    def graded_starts(
        self,
        entries: np.ndarray,
        targets: np.ndarray,
        label: int,
        zone_mm: float = ENTRY_ZONE_MM,
    ) -> np.ndarray:
        """Where breach grading begins for each ``(C, 3)`` screw.

        That is ``zone_mm`` past the first centreline point inside ``label``,
        walking from each entry toward its target -- the cortical entry plus
        :data:`ENTRY_ZONE_MM`.  A screw whose axis never enters the label keeps
        its own entry: there is no cortex to excuse, and it should read as the
        breach it is.  The shift never leaves less than
        :data:`MIN_BATCH_CANDIDATE_LENGTH_MM` of shaft, so a short screw is
        still graded rather than collapsing to a point that measures as
        flawless.
        """
        starts = np.asarray(entries, dtype=np.float64).reshape(-1, 3)
        ends = np.asarray(targets, dtype=np.float64).reshape(-1, 3)
        deltas = ends - starts
        lengths = np.linalg.norm(deltas, axis=1)
        if starts.shape[0] == 0 or float(lengths.max(initial=0.0)) <= 0.0:
            return starts.copy()
        directions = np.zeros_like(deltas)
        movable = lengths > 1e-12
        directions[movable] = deltas[movable] / lengths[movable, None]

        steps = np.arange(0.0, float(lengths.max()) + 1e-9, self._step)
        points = starts[:, None, :] + directions[:, None, :] * steps[None, :, None]
        d_out, _ = self.distances_at_points(points.reshape(-1, 3), label)
        inside = (d_out.reshape(starts.shape[0], steps.size) <= 0.0) & (
            steps[None, :] <= lengths[:, None]
        )
        entered = inside.any(axis=1)
        first = np.where(entered, steps[np.argmax(inside, axis=1)], 0.0)
        shift = np.where(entered, first + float(zone_mm), 0.0)
        shift = np.minimum(
            shift, np.maximum(lengths - MIN_BATCH_CANDIDATE_LENGTH_MM, 0.0)
        )
        return starts + directions * shift[:, None]

    def _batch_radial_offsets(self, directions: np.ndarray, radius: float) -> np.ndarray:
        """``(C, radial_samples, 3)`` perpendicular offsets, one frame per direction.

        The frame construction mirrors :meth:`_radial_offsets` — auxiliary axis
        at the smallest direction component, then two cross products — so a
        batch and a single evaluation sample the same points around a centre.
        """
        count = directions.shape[0]
        if self._radial <= 0:
            return np.zeros((count, 0, 3), dtype=np.float64)
        aux = np.zeros_like(directions)
        aux[np.arange(count), np.argmin(np.abs(directions), axis=1)] = 1.0
        u = self._normalise_rows(np.cross(directions, aux))
        v = self._normalise_rows(np.cross(directions, u))
        angles = 2.0 * math.pi * np.arange(self._radial, dtype=np.float64) / self._radial
        return radius * (
            np.cos(angles)[None, :, None] * u[:, None, :]
            + np.sin(angles)[None, :, None] * v[:, None, :]
        )

    @staticmethod
    def _normalise_rows(vectors: np.ndarray) -> np.ndarray:
        """Unit-length rows, leaving zero-length rows (degenerate frames) at zero."""
        norms = np.linalg.norm(vectors, axis=1)
        nonzero = norms > 0.0
        out = np.zeros_like(vectors)
        out[nonzero] = vectors[nonzero] / norms[nonzero, None]
        return out

    @staticmethod
    def _validate_side(side: Optional[str]) -> None:
        """Reject anything but ``None``, ``"left"`` or ``"right"``.

        Called at the top of :meth:`grade` and :meth:`evaluate_batch` rather
        than only where the ring is classified, because three paths never reach
        that classification at all -- a grader built without radial samples, an
        empty batch, and a zero-length screw -- and would otherwise accept a
        misspelt side in silence.
        """
        if side is not None and side not in ("left", "right"):
            raise ValueError(f"side must be 'left', 'right' or None, got {side!r}")

    @staticmethod
    def _medial_directions(directions: np.ndarray, side: str) -> np.ndarray:
        """Unit vectors from each pedicle toward the midline, perpendicular to the screw.

        The midline lies toward ``-X`` for a left pedicle and ``+X`` for a right
        one in LPS.  Projecting that axis out of the trajectory leaves the
        in-plane medial direction the radial ring is classified against.  A
        trajectory that runs along ``X`` has no such direction at all, and its
        row comes back zero for the caller to notice.
        """
        medial_sign = -1.0 if side == "left" else 1.0
        raw = np.zeros_like(directions)
        raw[:, 0] = medial_sign
        projected = raw - directions * (medial_sign * directions[:, 0])[:, None]
        return ScrewGrader._normalise_rows(projected)

    def _sample_membership(
        self, directions: np.ndarray, offsets: np.ndarray, side: Optional[str]
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """Which class each cylinder sample joins, per candidate.

        Returns ``(membership, degenerate)``: a ``(C, 1 + radial_samples, 3)``
        boolean array whose columns are medial / lateral / craniocaudal, and a
        ``(C,)`` mask of candidates with no medial direction perpendicular to
        the trajectory.  Both are ``None`` when there is no split to make --
        ``side=None``, or a grader built without radial samples, whose only
        sample is the centreline; the centreline's wall distance describes the
        nearest cortex in *any* direction, so classifying it as the medial wall
        would report zero margin for a comfortably contained screw.  The caller
        falls back to the undirected numbers instead, exactly as :meth:`grade`
        already did.

        The centreline sample (offset 0) joins *every* class: a centreline
        outside the label has left the vertebra in every direction at once, so
        counting it everywhere is the conservative reading, and it is excluded
        again from the wall reduction.
        """
        self._validate_side(side)
        count, radial = offsets.shape[0], offsets.shape[1]
        if side is None or radial == 0:
            return None, None
        membership = np.zeros((count, 1 + radial, 3), dtype=bool)
        membership[:, 0, :] = True
        medial = self._medial_directions(directions, side)
        degenerate = ~medial.any(axis=1)
        units = self._normalise_rows(offsets.reshape(-1, 3)).reshape(count, radial, 3)
        dots = np.einsum("crk,ck->cr", units, medial)
        membership[:, 1:, 0] = dots > MEDIAL_CONE_COS
        membership[:, 1:, 1] = dots < -MEDIAL_CONE_COS
        membership[:, 1:, 2] = ~(membership[:, 1:, 0] | membership[:, 1:, 1])
        membership[degenerate] = True
        return membership, degenerate

    @staticmethod
    def _directional_reductions(
        breach_per_offset: np.ndarray,
        wall_per_offset: np.ndarray,
        breach: np.ndarray,
        min_wall: np.ndarray,
        membership: Optional[np.ndarray],
        degenerate: Optional[np.ndarray],
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """``(medial, lateral, craniocaudal, medial_wall)`` from per-offset extremes.

        The centreline axis has already been collapsed, so each class is a max
        (or a min) over the offsets it owns.  A candidate with no medial
        direction falls back to the undirected numbers rather than silently
        reporting a zero medial breach for a screw that plainly breached.
        """
        if membership is None:
            return breach, breach, breach, min_wall
        classes = [
            np.where(membership[:, :, index], breach_per_offset, -np.inf).max(axis=1)
            for index in range(3)
        ]
        wall_member = membership[:, :, 0].copy()
        wall_member[:, 0] = False           # the centreline is nobody's wall sample
        medial_wall = np.where(wall_member, wall_per_offset, np.inf).min(axis=1)
        medial_wall = np.where(
            np.isfinite(medial_wall) & (classes[0] <= 0.0), medial_wall, 0.0
        )
        if degenerate is not None and degenerate.any():
            for values in classes:
                values[degenerate] = breach[degenerate]
            medial_wall[degenerate] = min_wall[degenerate]
        return classes[0], classes[1], classes[2], medial_wall

    def _evaluate_slice(
        self,
        starts: np.ndarray,
        deltas: np.ndarray,
        offsets: np.ndarray,
        n_samples: int,
        label: int,
        membership: Optional[np.ndarray] = None,
        degenerate: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, ...]:
        """One chunk of :meth:`evaluate_batch`, reduced along its sample axes."""
        count = starts.shape[0]
        per_step = 1 + offsets.shape[1]
        flat = self._batch_points(starts, deltas, offsets, np.linspace(0.0, 1.0, n_samples)).reshape(-1, 3)

        indices, inside = self._indices(flat)
        d_out, d_in = self._lookup(self._maps_for(int(label)), indices, inside)
        d_out = d_out.reshape(count, n_samples, per_step)
        d_in = d_in.reshape(count, n_samples, per_step)
        # Collapse the centreline axis first.  Every figure below -- undirected
        # or directional -- is a max (or a min) over some subset of the offsets,
        # so reducing the steps once is both cheaper and exactly equivalent to
        # reducing each subset over the full sample grid.
        breach_per_offset = d_out.max(axis=1)                                  # (C, P)
        wall_per_offset = np.where(d_out == 0.0, d_in, np.inf).min(axis=1)     # (C, P)
        breach = breach_per_offset.max(axis=1)
        min_wall = wall_per_offset.min(axis=1)
        min_wall = np.where(np.isfinite(min_wall) & (breach <= 0.0), min_wall, 0.0)

        if self._ct_array is None:
            mean_hu = np.full(count, np.nan)
            min_hu = mean_hu.copy()
        else:
            hu = self._hu_in_label(indices, inside, label).reshape(count, -1)
            sampled = np.isfinite(hu)
            counts = sampled.sum(axis=1)
            mean_hu = np.full(count, NO_BONE_HU, dtype=np.float64)
            np.divide(
                np.where(sampled, hu, 0.0).sum(axis=1), counts, out=mean_hu, where=counts > 0
            )
            min_hu = np.where(
                counts > 0, np.where(sampled, hu, np.inf).min(axis=1), NO_BONE_HU
            )
        directional = self._directional_reductions(
            breach_per_offset, wall_per_offset, breach, min_wall, membership, degenerate
        )
        return (breach, min_wall, mean_hu, min_hu, *directional)

    @staticmethod
    def _batch_points(
        starts: np.ndarray, deltas: np.ndarray, offsets: np.ndarray, fractions: np.ndarray,
    ) -> np.ndarray:
        centres = starts[:, None, :] + deltas[:, None, :] * fractions[None, :, None]
        points = np.empty((*centres.shape[:2], 1 + offsets.shape[1], 3), dtype=np.float64)
        points[:, :, 0, :] = centres
        points[:, :, 1:, :] = centres[:, :, None, :] + offsets[:, None, :, :]
        return points

    @staticmethod
    def grade_from_breach(breach_mm: float) -> str:
        if breach_mm <= 0.0:
            return "A"
        for grade in ("B", "C", "D"):
            if breach_mm < BREACH_GRADE_LIMITS_MM[grade]:
                return grade
        return "E"

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def grids_match(ct_image: sitk.Image, mask_image: sitk.Image) -> bool:
        """Whether the two volumes are voxel-aligned closely enough to share indices.

        Sizes must be equal; spacing is compared relatively
        (:data:`GRID_SPACING_RTOL`), the direction cosines absolutely
        (:data:`GRID_DIRECTION_ATOL`), and the origins within
        :data:`GRID_ORIGIN_VOXEL_FRACTION` of the *smaller* voxel — a
        sub-hundredth-of-a-voxel offset cannot move a sample into a different
        voxel, whereas an absolute millimetre tolerance is simultaneously too
        tight for a float32 origin round-trip and too loose for a fine volume.

        Callers that can repair a mismatch should resample the mask with
        :func:`resample_mask_to_ct` rather than fail.
        """
        if tuple(ct_image.GetSize()) != tuple(mask_image.GetSize()):
            return False
        ct_spacing = np.asarray(ct_image.GetSpacing(), dtype=np.float64)
        mask_spacing = np.asarray(mask_image.GetSpacing(), dtype=np.float64)
        if not np.allclose(ct_spacing, mask_spacing, rtol=GRID_SPACING_RTOL, atol=0.0):
            return False
        if not np.allclose(
            ct_image.GetDirection(),
            mask_image.GetDirection(),
            rtol=0.0,
            atol=GRID_DIRECTION_ATOL,
        ):
            return False
        voxel = float(min(mask_spacing.min(), ct_spacing.min()))
        return bool(
            np.allclose(
                ct_image.GetOrigin(),
                mask_image.GetOrigin(),
                rtol=0.0,
                atol=GRID_ORIGIN_VOXEL_FRACTION * voxel,
            )
        )

    @classmethod
    def _require_same_grid(cls, mask_image: sitk.Image, ct_image: sitk.Image) -> None:
        """Reject a CT that is not voxel-aligned with the mask (it is sampled by mask index)."""
        if not cls.grids_match(ct_image, mask_image):
            raise ValueError("ct_image and mask_image must share the same grid")

    def _centreline(self, entry: Point3, target: Point3) -> List[np.ndarray]:
        start = np.asarray(entry, dtype=np.float64)
        end = np.asarray(target, dtype=np.float64)
        length = float(np.linalg.norm(end - start))
        n_steps = max(1, int(round(length / self._step)))
        return [start + (end - start) * (i / n_steps) for i in range(n_steps + 1)]

    def _radial_offsets(self, direction: np.ndarray, radius: float) -> List[np.ndarray]:
        abs_d = np.abs(direction)
        aux = np.zeros(3)
        aux[int(np.argmin(abs_d))] = 1.0
        u = np.cross(direction, aux)
        u /= np.linalg.norm(u)
        v = np.cross(direction, u)
        v /= np.linalg.norm(v)
        return [
            radius * (math.cos(2 * math.pi * k / self._radial) * u + math.sin(2 * math.pi * k / self._radial) * v)
            for k in range(self._radial)
        ]

    def _indices(self, points: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Vectorised ``TransformPhysicalPointToIndex`` plus a bounds test.

        Returns ``(indices_zyx, inside)``: an ``(N, 3)`` int array of array
        indices and an ``(N,)`` bool mask of the points that land in the volume.
        Index values for out-of-volume points are clamped and must not be used.
        ITK rounds half-integers up, hence ``floor(x + 0.5)``; the identity
        direction enforced in ``__init__`` is what makes the axis-wise form
        valid. Indices are clipped before the integer cast so that huge or
        non-finite coordinates cannot overflow.
        """
        pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        with np.errstate(invalid="ignore"):
            continuous = (pts - self._origin) / self._spacing
        continuous = np.where(np.isfinite(continuous), continuous, -1.0)
        clipped = np.clip(np.floor(continuous + 0.5), -1.0, self._size.astype(np.float64))
        idx_xyz = clipped.astype(np.int64)
        inside = np.all((idx_xyz >= 0) & (idx_xyz < self._size), axis=1)
        return idx_xyz[:, ::-1], inside

    def _maps_for(self, label: int) -> Optional[_DistanceMaps]:
        if label in self._maps:
            return self._maps[label]
        binary = self._mask_array == label
        if not binary.any():
            self._maps[label] = None
            return None
        coords = np.argwhere(binary)
        pad = np.ceil(self._crop_margin / np.asarray(self._sampling_zyx)).astype(int)
        lo = np.maximum(coords.min(axis=0) - pad, 0)
        hi = np.minimum(coords.max(axis=0) + pad + 1, np.asarray(binary.shape))
        crop = binary[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
        outside = ndi.distance_transform_edt(~crop, sampling=self._sampling_zyx)
        inside = ndi.distance_transform_edt(crop, sampling=self._sampling_zyx)
        maps = _DistanceMaps(outside.astype(np.float32), inside.astype(np.float32), lo)
        self._maps[label] = maps
        return maps

    @staticmethod
    def _on_map(maps: _DistanceMaps, idx_zyx: np.ndarray, in_volume: bool) -> bool:
        local = np.asarray(idx_zyx, dtype=np.int64) - maps.crop_min
        return bool(in_volume) and bool(np.all((local >= 0) & (local < maps.shape)))

    def _clamp_to_crop(self, maps: _DistanceMaps, point: np.ndarray) -> np.ndarray:
        """``point`` (LPS mm) pulled into the physical box of the cropped maps."""
        lo_xyz = maps.crop_min[::-1].astype(np.float64)
        hi_xyz = lo_xyz + maps.shape[::-1].astype(np.float64) - 1.0
        return np.clip(
            np.asarray(point, dtype=np.float64),
            self._origin + lo_xyz * self._spacing,
            self._origin + hi_xyz * self._spacing,
        )

    def _outward_normal(self, maps: _DistanceMaps, idx_zyx: np.ndarray) -> Optional[np.ndarray]:
        """Unit LPS direction in which the outside distance grows at one voxel.

        Central differences of ``maps.outside`` (one-sided at the crop edge);
        ``None`` off the cropped map or where the distance is flat.  The
        identity direction enforced in ``__init__`` makes index axes LPS axes.
        """
        local = np.asarray(idx_zyx, dtype=np.int64) - maps.crop_min
        if np.any(local < 0) or np.any(local >= maps.shape):
            return None
        grad_zyx = np.zeros(3, dtype=np.float64)
        for axis in range(3):
            plus, minus = local.copy(), local.copy()
            plus[axis] = min(local[axis] + 1, maps.shape[axis] - 1)
            minus[axis] = max(local[axis] - 1, 0)
            steps = plus[axis] - minus[axis]
            if steps:
                rise = float(maps.outside[tuple(plus)]) - float(maps.outside[tuple(minus)])
                grad_zyx[axis] = rise / (steps * self._sampling_zyx[axis])
        norm = float(np.linalg.norm(grad_zyx))
        return grad_zyx[::-1] / norm if norm > 0.0 else None

    def _lookup(
        self, maps: Optional[_DistanceMaps], idx_zyx: np.ndarray, inside: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Outside/inside distances per sample; samples off the cropped maps
        score ``crop_margin_mm`` outside and 0 mm inside."""
        d_out = np.full(idx_zyx.shape[0], self._crop_margin, dtype=np.float64)
        d_in = np.zeros(idx_zyx.shape[0], dtype=np.float64)
        if maps is None or idx_zyx.shape[0] == 0:
            return d_out, d_in
        local = idx_zyx - maps.crop_min
        on_map = inside & np.all((local >= 0) & (local < maps.shape), axis=1)
        sel = local[on_map]
        d_out[on_map] = maps.outside[sel[:, 0], sel[:, 1], sel[:, 2]]
        d_in[on_map] = maps.inside[sel[:, 0], sel[:, 1], sel[:, 2]]
        return d_out, d_in
