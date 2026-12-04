"""
Tests for AutoScrewPlanner — automatic pedicle screw trajectory planning.

Uses synthetic SimpleITK volumes with known geometry so that expected
entry/target points, HU profiles, and Gertzbein grades can be verified
analytically.
"""

import math
import os
import sys
from unittest.mock import Mock

import numpy as np
import pytest
import SimpleITK as sitk

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from src.core.auto_screw_planner import AutoScrewPlanner, PlannedScrew
from src.core.pedicle_analyzer import (
    ENDPLATE_REFERENCE_NEIGHBOURS,
    ENDPLATE_REFERENCE_WARNING_PREFIX,
    NO_REFERENCE_AIM_OPTIMIZER,
    endplate_fit_warning,
    endplate_no_reference_warning,
)
from src.core.planner_config import PlannerConfig
from src.core.screw_grading import GradeResult
from src.core.vertebra import PedicleAnalysisResult, Vertebra

# ---------------------------------------------------------------------------
# Helpers for building synthetic CT and mask volumes
# ---------------------------------------------------------------------------

def _make_image(
    array: np.ndarray,
    spacing: tuple = (1.0, 1.0, 1.0),
    origin: tuple = (0.0, 0.0, 0.0),
) -> sitk.Image:
    """Wrap a numpy (z, y, x) array into a SimpleITK image.

    ``spacing`` and ``origin`` are given in numpy (z, y, x) order and
    will be reversed internally to match SimpleITK's (x, y, z) convention.
    """
    img = sitk.GetImageFromArray(array)
    img.SetSpacing(tuple(reversed(spacing)))
    img.SetOrigin(tuple(reversed(origin)))
    return img


def _make_bone_cylinder(
    shape: tuple = (40, 60, 60),
    label: int = 27,
    hu_value: float = 500.0,
    spacing: tuple = (1.0, 1.0, 1.0),
) -> tuple:
    """Create a synthetic CT + mask with a simple vertebra shape.

    The vertebra consists of:
    - A vertebral body (anterior, lower y): z=[10..30], y=[10..30], x=[20..40]
    - Left pedicle:  z=[10..30], y=[30..45], x=[35..45]
    - Right pedicle: z=[10..30], y=[30..45], x=[15..25]

    Returns (ct_image, mask_image).
    """
    ct_arr = np.full(shape, -1000.0, dtype=np.float32)  # Air
    mask_arr = np.zeros(shape, dtype=np.uint8)

    # Vertebral body (anterior = lower y in LPS with identity direction).
    ct_arr[10:30, 5:32, 20:40] = hu_value
    mask_arr[10:30, 5:32, 20:40] = label

    # Left pedicle (higher x = patient left).
    ct_arr[10:30, 30:45, 35:45] = hu_value
    mask_arr[10:30, 30:45, 35:45] = label

    # Right pedicle (lower x = patient right).
    ct_arr[10:30, 30:45, 15:25] = hu_value
    mask_arr[10:30, 30:45, 15:25] = label

    ct_img = _make_image(ct_arr, spacing)
    mask_img = _make_image(mask_arr, spacing)
    return ct_img, mask_img


def _make_thin_medial_wall_phantom(
    label: int = 27,
    hu_value: float = 500.0,
    medial_edge: int = 39,
    lateral_edge: int = 50,
) -> tuple:
    """A left corridor whose medial wall only survives a lateral entry.

    The vertebral body is deliberately generous (x = 15..59, y = 5..31) so that
    nothing but the pedicle corridor can ever breach.  The corridor itself runs
    ``x = medial_edge..lateral_edge``, and the analysis hands the planner an
    isthmus centre at x = 40 on a straight posteroanterior axis: a 4.0 mm screw
    placed on that axis spans x = 38..42 and hangs into the canal, while the
    same screw a couple of millimetres lateral is fully contained.

    ``lateral_edge`` narrows the corridor for the case where no shift can save
    the medial wall.
    """
    shape = (40, 60, 70)
    ct_arr = np.full(shape, -1000.0, dtype=np.float32)
    mask_arr = np.zeros(shape, dtype=np.uint8)

    ct_arr[10:30, 5:32, 15:60] = hu_value
    mask_arr[10:30, 5:32, 15:60] = label

    ct_arr[14:27, 30:46, medial_edge:lateral_edge] = hu_value
    mask_arr[14:27, 30:46, medial_edge:lateral_edge] = label

    return _make_image(ct_arr), _make_image(mask_arr)


def _make_sloped_lamina_phantom(
    label: int = 27,
    hu_value: float = 500.0,
) -> tuple:
    """A left corridor whose posterior cortex recedes (slopes) with x.

    Like :func:`_make_thin_medial_wall_phantom`, the vertebral body is
    generous (x = 15..59, y = 5..31) so only the pedicle corridor can ever
    breach.  The corridor's posterior surface is not flat here, though: at
    the pedicle centre (x = 40) it sits at y = 44, and it steps 2 mm closer
    to the body for every millimetre lateral out to x = 43 (y = 38), then
    holds flat.  A lateral shift that merely translates an already-seated
    entry keeps its old y and so lands in the air behind the receded
    cortex at every one of the three shifts; only a shift that re-seats on
    the cortex with ``_find_entry_point`` finds a valid entry at all.
    """
    shape = (40, 60, 70)
    ct_arr = np.full(shape, -1000.0, dtype=np.float32)
    mask_arr = np.zeros(shape, dtype=np.uint8)

    ct_arr[10:30, 5:32, 15:60] = hu_value
    mask_arr[10:30, 5:32, 15:60] = label

    for x in range(39, 60):
        y_top = max(46 - 2 * (min(x, 43) - 39), 32)
        ct_arr[14:27, 30:y_top, x] = hu_value
        mask_arr[14:27, 30:y_top, x] = label

    return _make_image(ct_arr), _make_image(mask_arr)


def _make_narrow_ridge_phantom(
    label: int = 27,
    hu_value: float = 500.0,
) -> tuple:
    """A block with a 3 mm ridge the centreline follows but a 6 mm shaft breaches.

    ``_longest_length_from`` only samples the centreline, so it cannot see that
    a ridge just wide enough for the axis is too narrow for the full-diameter
    screw around it. The block occupies z=[10:30], y=[30:60], x=[20:41]; the
    ridge, same label, runs anteriorly from the block along x=[29:32] at
    z=[19:22], y=[5:30] -- 3 mm wide, so a 6 mm screw centred on it hangs a
    breach on either side while the centreline itself stays inside.
    """
    shape = (40, 80, 60)
    ct_arr = np.full(shape, -1000.0, dtype=np.float32)
    mask_arr = np.zeros(shape, dtype=np.uint8)

    ct_arr[10:30, 30:60, 20:41] = hu_value
    mask_arr[10:30, 30:60, 20:41] = label

    ct_arr[19:22, 5:30, 29:32] = hu_value
    mask_arr[19:22, 5:30, 29:32] = label

    return _make_image(ct_arr), _make_image(mask_arr)


def _make_lamina_over_air_phantom(
    label: int = 27,
    hu_value: float = 500.0,
) -> tuple:
    """A block with a same-label lamina sitting behind a 3 mm air gap.

    ``seat_on_cortex`` walks back along the trajectory to the first bone
    surface it meets, which is the lamina -- but the drill cannot reach that
    surface without first crossing the air pocket, so ``dorsal_approach_clear``
    must reject it. Block z=[10:30], y=[5:50], x=[20:41]; lamina, same label,
    at y=[53:56]; air gap at y=[50:53].
    """
    shape = (40, 80, 60)
    ct_arr = np.full(shape, -1000.0, dtype=np.float32)
    mask_arr = np.zeros(shape, dtype=np.uint8)

    ct_arr[10:30, 5:50, 20:41] = hu_value
    mask_arr[10:30, 5:50, 20:41] = label

    ct_arr[10:30, 53:56, 20:41] = hu_value
    mask_arr[10:30, 53:56, 20:41] = label

    return _make_image(ct_arr), _make_image(mask_arr)


def _make_open_box_phantom(
    label: int = 27,
    hu_value: float = 500.0,
) -> tuple:
    """A single block with no ridge, no lamina, and no medial wall to breach.

    Pins the preference order when every candidate is equally safe: the
    re-seated head with the longest fitting tip should win the tie. Block
    z=[10:30], y=[5:50], x=[20:41].
    """
    shape = (40, 80, 60)
    ct_arr = np.full(shape, -1000.0, dtype=np.float32)
    mask_arr = np.zeros(shape, dtype=np.uint8)

    ct_arr[10:30, 5:50, 20:41] = hu_value
    mask_arr[10:30, 5:50, 20:41] = label

    return _make_image(ct_arr), _make_image(mask_arr)


def _make_vertebra(
    label: int = 27,
    name: str = "L5",
    centroid_lps: np.ndarray = None,
) -> Vertebra:
    """Create a minimal Vertebra for testing."""
    if centroid_lps is None:
        centroid_lps = np.array([30.0, 25.0, 20.0])
    return Vertebra(
        label=label,
        name=name,
        centroid_lps=centroid_lps,
        bounding_box=(np.array([15.0, 10.0, 10.0]), np.array([45.0, 45.0, 30.0])),
        volume_mm3=5000.0,
        mask_indices=np.array([[20, 20, 20], [30, 30, 30]]),
    )


def _make_analysis(
    label: int = 27,
    name: str = "L5",
    left_center: np.ndarray = None,
    right_center: np.ndarray = None,
    left_axis: np.ndarray = None,
    right_axis: np.ndarray = None,
    left_width: float = 8.0,
    right_width: float = 8.0,
    body_center: np.ndarray = None,
    upper_endplate_normal: np.ndarray = None,
    success: bool = True,
) -> PedicleAnalysisResult:
    """Create a PedicleAnalysisResult with sensible defaults for the
    synthetic bone cylinder geometry."""
    vertebra = _make_vertebra(label, name)

    if left_center is None:
        left_center = np.array([40.0, 37.0, 20.0])
    if right_center is None:
        right_center = np.array([20.0, 37.0, 20.0])
    if left_axis is None:
        # Points toward the body (anteriorly / -Y) from the pedicle.
        axis = np.array([0.0, -1.0, 0.0])
        left_axis = axis / np.linalg.norm(axis)
    if right_axis is None:
        axis = np.array([0.0, -1.0, 0.0])
        right_axis = axis / np.linalg.norm(axis)
    if body_center is None:
        body_center = np.array([30.0, 18.0, 20.0])

    return PedicleAnalysisResult(
        vertebra=vertebra,
        left_pedicle_center=left_center,
        right_pedicle_center=right_center,
        left_pedicle_axis=left_axis,
        right_pedicle_axis=right_axis,
        left_pedicle_width=left_width,
        right_pedicle_width=right_width,
        vertebral_body_center=body_center,
        upper_endplate_normal=upper_endplate_normal,
        success=success,
    )


# ---------------------------------------------------------------------------
# PlannedScrew dataclass tests
# ---------------------------------------------------------------------------

class TestPlannedScrewDataclass:
    """Verify PlannedScrew construction and validation."""

    def test_basic_construction(self):
        ps = PlannedScrew(
            vertebra_name="L4",
            side="left",
            entry_lps=np.array([1.0, 2.0, 3.0]),
            target_lps=np.array([1.0, 2.0, 33.0]),
            length_mm=30.0,
            diameter_mm=6.0,
            convergence_angle=10.0,
            craniocaudal_angle=5.0,
            mean_bone_density=450.0,
            min_bone_density=250.0,
            gertzbein_grade="A",
            confidence=0.85,
        )
        assert ps.vertebra_name == "L4"
        assert ps.side == "left"
        assert ps.entry_lps.dtype == np.float64
        assert ps.target_lps.shape == (3,)
        assert ps.warnings == []

    def test_warnings_list(self):
        ps = PlannedScrew(
            vertebra_name="T12",
            side="right",
            entry_lps=[0, 0, 0],
            target_lps=[0, 0, 30],
            length_mm=30.0,
            diameter_mm=5.0,
            convergence_angle=0.0,
            craniocaudal_angle=0.0,
            mean_bone_density=300.0,
            min_bone_density=200.0,
            gertzbein_grade="B",
            confidence=0.5,
            warnings=["test warning"],
        )
        assert len(ps.warnings) == 1
        assert ps.warnings[0] == "test warning"


# ---------------------------------------------------------------------------
# AutoScrewPlanner: entry point finding
# ---------------------------------------------------------------------------

class TestEntryPointFinding:
    """Test _find_entry_point with synthetic bone geometry."""

    def test_entry_point_on_posterior_surface(self):
        """Entry should be on or near the posterior boundary of bone."""
        ct, mask = _make_bone_cylinder()
        planner = AutoScrewPlanner(ct, mask)

        # Left pedicle centre is at (40, 37, 20) in LPS.
        # Pedicle spans y=[30..45] in array coords.
        # Posterior axis = +Y in LPS.
        center = np.array([40.0, 37.0, 20.0])
        axis = np.array([0.0, 1.0, 0.0])  # posterior direction

        entry = planner._find_entry_point(center, axis, vertebra_label=27)

        assert entry is not None
        # Entry y should be near the posterior boundary (y~44).
        # The bone extends to y=44 in array-index space.
        # With identity direction, physical y == index y.
        assert entry[1] > 40.0  # well into the posterior region
        assert entry[1] < 46.0  # not outside the bone

    def test_entry_returns_none_outside_volume(self):
        """If pedicle centre is outside volume, return None."""
        ct, mask = _make_bone_cylinder(shape=(10, 10, 10))
        planner = AutoScrewPlanner(ct, mask)

        center = np.array([100.0, 100.0, 100.0])
        axis = np.array([0.0, 1.0, 0.0])

        entry = planner._find_entry_point(center, axis, vertebra_label=27)
        assert entry is None

    def test_entry_is_none_when_the_posterior_ray_never_leaves_bone(self):
        """A mask cut off posteriorly has no posterior surface to enter at.

        The pedicles here run into the volume's posterior edge (y = 44), so
        the posterior ray is still in bone when it leaves the volume.  The
        anterior ray's exit is the vertebral body's *anterior* cortex, which
        is not an entry point; the side is skipped instead.
        """
        ct, mask = _make_bone_cylinder(shape=(40, 45, 60))
        planner = AutoScrewPlanner(ct, mask, config=PlannerConfig(mode="legacy"))

        entry = planner._find_entry_point(
            np.array([40.0, 37.0, 20.0]), np.array([0.0, 1.0, 0.0]), vertebra_label=27
        )
        screw, reason = planner._plan_screw(_make_analysis(), "left")

        assert entry is None
        assert screw is None
        assert reason == "no left entry point on the posterior surface"

    def test_entry_uses_vertebra_label_not_adjacent_high_hu(self):
        _, mask = _make_bone_cylinder()
        ct_arr = np.full((40, 60, 60), 1200.0, dtype=np.float32)
        ct = _make_image(ct_arr)
        planner = AutoScrewPlanner(ct, mask)

        entry = planner._find_entry_point(
            np.array([40.0, 37.0, 20.0]),
            np.array([0.0, 1.0, 0.0]),
            vertebra_label=27,
        )

        assert entry is not None
        assert 40.0 < entry[1] < 45.0


# ---------------------------------------------------------------------------
# AutoScrewPlanner: target point finding
# ---------------------------------------------------------------------------

class TestTargetPointFinding:
    """Test _find_target_point with synthetic geometry."""

    def test_endplate_aligned_target_z_uses_sagittal_plane_slope(self):
        normal = np.array([0.0, -0.2, 1.0])
        normal /= np.linalg.norm(normal)
        entry = np.array([40.0, 43.0, 20.0])

        target_z = AutoScrewPlanner._endplate_aligned_target_z(
            entry,
            target_y=18.0,
            upper_endplate_normal=normal,
        )

        assert target_z == pytest.approx(15.0)

    def test_target_in_anterior_body(self):
        """Target should be inside the vertebral body, anterior to entry."""
        ct, mask = _make_bone_cylinder()
        planner = AutoScrewPlanner(ct, mask)

        entry = np.array([40.0, 43.0, 20.0])
        axis = np.array([0.0, 1.0, 0.0])
        body_center = np.array([30.0, 20.0, 20.0])

        target = planner._find_target_point(entry, axis, body_center, vertebra_label=27)

        assert target is not None
        # Target should be anterior to entry (lower y in LPS).
        assert target[1] < entry[1]

    def test_target_respects_length_constraint(self):
        """Target distance from entry should not exceed MAX_SCREW_LENGTH."""
        ct, mask = _make_bone_cylinder()
        planner = AutoScrewPlanner(ct, mask)

        entry = np.array([40.0, 43.0, 20.0])
        axis = np.array([0.0, 1.0, 0.0])
        body_center = np.array([30.0, 18.0, 20.0])

        target = planner._find_target_point(entry, axis, body_center, vertebra_label=27)
        length = np.linalg.norm(target - entry)
        assert length <= planner.MAX_SCREW_LENGTH + 0.1

    def test_local_target_search_prefers_lower_breach_candidate(self, monkeypatch):
        ct, mask = _make_bone_cylinder()
        planner = AutoScrewPlanner(ct, mask)
        entry = np.array([40.0, 43.0, 20.0])
        body_center = np.array([30.0, 18.0, 20.0])

        monkeypatch.setattr(
            planner,
            "_find_target_point",
            lambda _entry, _axis, anchor, _label: np.array(
                [anchor[0], 10.0, anchor[2]]
            ),
        )
        monkeypatch.setattr(
            planner,
            "_evaluate_gertzbein_grade",
            lambda _entry, target, _diameter, _label: (
                "A",
                abs(target[0] - 33.0),
            ),
        )
        monkeypatch.setattr(
            planner,
            "_sample_hu_along_trajectory",
            lambda *_args, **_kwargs: (500.0, 300.0, []),
        )

        target = planner._find_best_target(
            entry,
            np.array([0.0, 1.0, 0.0]),
            body_center,
            vertebra_label=27,
            diameter=6.0,
            side="left",
        )

        assert target is not None
        assert target[0] == pytest.approx(33.0)

    def test_local_target_search_keeps_target_on_entry_side_of_midline(
        self,
        monkeypatch,
    ):
        ct, mask = _make_bone_cylinder()
        planner = AutoScrewPlanner(ct, mask)
        entry = np.array([40.0, 43.0, 20.0])
        body_center = np.array([30.0, 18.0, 20.0])

        monkeypatch.setattr(
            planner,
            "_find_target_point",
            lambda _entry, _axis, anchor, _label: np.array(
                [anchor[0], 10.0, anchor[2]]
            ),
        )
        monkeypatch.setattr(
            planner,
            "_evaluate_gertzbein_grade",
            lambda _entry, target, _diameter, _label: (
                "A",
                0.0 if target[0] < body_center[0] else 1.0,
            ),
        )
        monkeypatch.setattr(
            planner,
            "_sample_hu_along_trajectory",
            lambda *_args, **_kwargs: (500.0, 300.0, []),
        )

        target = planner._find_best_target(
            entry,
            np.array([0.0, 1.0, 0.0]),
            body_center,
            vertebra_label=27,
            diameter=6.0,
            side="left",
        )

        assert target is not None
        assert target[0] >= body_center[0]

    def test_local_target_search_rejects_excessive_convergence(self, monkeypatch):
        ct, mask = _make_bone_cylinder()
        planner = AutoScrewPlanner(ct, mask)
        entry = np.array([55.0, 43.0, 20.0])
        body_center = np.array([30.0, 18.0, 20.0])

        monkeypatch.setattr(
            planner,
            "_find_target_point",
            lambda _entry, _axis, anchor, _label: np.array(
                [anchor[0], 10.0, anchor[2]]
            ),
        )
        monkeypatch.setattr(
            planner,
            "_evaluate_gertzbein_grade",
            lambda *_args: ("A", 0.0),
        )
        monkeypatch.setattr(
            planner,
            "_sample_hu_along_trajectory",
            lambda *_args, **_kwargs: (500.0, 300.0, []),
        )

        target = planner._find_best_target(
            entry,
            np.array([0.0, 1.0, 0.0]),
            body_center,
            vertebra_label=27,
            diameter=6.0,
            side="left",
        )

        assert target is not None
        assert planner._compute_convergence_angle(entry, target, "left") <= (
            planner.MAX_CONVERGENCE_ANGLE
        )

    def test_extended_lateral_grid_recovers_more_lumbar_candidates(self, monkeypatch):
        ct, mask = _make_bone_cylinder()
        planner = AutoScrewPlanner(ct, mask)
        entry = np.array([50.0, 43.0, 20.0])
        body_center = np.array([30.0, 18.0, 20.0])

        def find_target(_entry, _axis, anchor, _label):
            if anchor[0] >= 45.0 and anchor[2] == pytest.approx(20.0):
                return np.array([45.0, 10.0, 20.0])
            return None

        monkeypatch.setattr(planner, "_find_target_point", find_target)
        monkeypatch.setattr(
            planner,
            "_evaluate_gertzbein_grade",
            lambda *_args: ("A", 0.0),
        )
        monkeypatch.setattr(
            planner,
            "_sample_hu_along_trajectory",
            lambda *_args, **_kwargs: (500.0, 300.0, []),
        )

        target = planner._find_best_target(
            entry,
            np.array([0.0, 1.0, 0.0]),
            body_center,
            vertebra_label=27,
            diameter=6.5,
            side="left",
        )

        assert target == pytest.approx((45.0, 10.0, 20.0))


# ---------------------------------------------------------------------------
# AutoScrewPlanner: HU sampling
# ---------------------------------------------------------------------------

class TestHUSampling:
    """Test HU sampling along trajectory."""

    def test_uniform_hu_sampling(self):
        """A trajectory inside uniform bone should report that HU value."""
        hu_val = 600.0
        ct, mask = _make_bone_cylinder(hu_value=hu_val)
        planner = AutoScrewPlanner(ct, mask)

        # Trajectory entirely within bone, radius small enough to stay inside.
        entry = np.array([30.0, 25.0, 20.0])
        target = np.array([30.0, 15.0, 20.0])

        mean_hu, min_hu, samples = planner._sample_hu_along_trajectory(
            entry, target, diameter=5.0,
        )

        assert mean_hu == pytest.approx(hu_val)
        assert min_hu == pytest.approx(hu_val)
        # The raw sample list is no longer returned by the shared grader.
        assert samples == []

    def test_empty_trajectory(self):
        """Zero-length trajectory should return zeros."""
        ct, mask = _make_bone_cylinder()
        planner = AutoScrewPlanner(ct, mask)

        point = np.array([30.0, 20.0, 20.0])
        mean_hu, min_hu, samples = planner._sample_hu_along_trajectory(
            point, point, diameter=5.0,
        )
        assert mean_hu == 0.0
        assert min_hu == 0.0
        assert samples == []


# ---------------------------------------------------------------------------
# AutoScrewPlanner: Gertzbein grade evaluation
# ---------------------------------------------------------------------------

class TestGertzbeinGradeEvaluation:
    """Test Gertzbein-Robbins grading logic."""

    def test_grade_a_fully_intrapedicular(self):
        """Trajectory entirely within bone should give grade A."""
        ct, mask = _make_bone_cylinder()
        planner = AutoScrewPlanner(ct, mask)

        # Small diameter screw well inside the body.
        entry = np.array([30.0, 25.0, 20.0])
        target = np.array([30.0, 15.0, 20.0])

        grade, breach = planner._evaluate_gertzbein_grade(
            entry, target, diameter=4.0, vertebra_label=27,
        )

        assert grade == "A"
        assert breach == 0.0

    def test_grade_with_partial_breach(self):
        """Trajectory near the bone edge should produce a non-A grade."""
        ct, mask = _make_bone_cylinder()
        planner = AutoScrewPlanner(ct, mask)

        # Place screw at the very edge of the mask so radial samples
        # extend outside.
        entry = np.array([39.0, 25.0, 20.0])
        target = np.array([39.0, 15.0, 20.0])

        grade, breach = planner._evaluate_gertzbein_grade(
            entry, target, diameter=6.0, vertebra_label=27,
        )

        # With centreline at x=39 and radius=3, some radial points
        # will be at x=42 which is outside the body (ends at x=40).
        # Expect breach > 0.
        assert grade in ("B", "C", "D", "E")
        assert breach > 0.0

    def test_grade_e_outside_bone(self):
        """Trajectory fully outside bone with large diameter should give grade E.

        When the centreline is outside the mask, breach distance equals
        the screw radius.  We use a large diameter (14mm, radius 7mm)
        so that the breach exceeds 6mm and triggers Grade E.
        """
        ct, mask = _make_bone_cylinder()
        planner = AutoScrewPlanner(ct, mask)

        entry = np.array([5.0, 5.0, 5.0])
        target = np.array([5.0, 5.0, 10.0])

        grade, breach = planner._evaluate_gertzbein_grade(
            entry, target, diameter=14.0, vertebra_label=27,
        )
        assert grade == "E"
        assert breach >= 6.0


# ---------------------------------------------------------------------------
# AutoScrewPlanner: confidence scoring
# ---------------------------------------------------------------------------

class TestConfidenceScoring:
    """Test _calculate_confidence with known inputs."""

    def test_grade_a_high_hu_high_margin(self):
        """Grade A, high HU, wide pedicle should yield high confidence."""
        ct, mask = _make_bone_cylinder()
        planner = AutoScrewPlanner(ct, mask)

        confidence = planner._calculate_confidence(
            grade="A", mean_hu=700.0, pedicle_width=10.0, diameter=5.0,
        )
        # Base 0.6 + HU ~0.17 + margin ~0.2 = ~0.97
        assert confidence > 0.8
        assert confidence <= 1.0

    def test_grade_e_zero_confidence(self):
        """Grade E should produce very low confidence."""
        ct, mask = _make_bone_cylinder()
        planner = AutoScrewPlanner(ct, mask)

        confidence = planner._calculate_confidence(
            grade="E", mean_hu=100.0, pedicle_width=5.0, diameter=5.0,
        )
        assert confidence < 0.1

    def test_confidence_range(self):
        """Confidence should always be in [0.0, 1.0]."""
        ct, mask = _make_bone_cylinder()
        planner = AutoScrewPlanner(ct, mask)

        for grade in ("A", "B", "C", "D", "E"):
            for hu in (0, 200, 500, 1000):
                for width, diam in ((4.0, 4.0), (8.0, 6.0), (12.0, 8.5)):
                    c = planner._calculate_confidence(grade, hu, width, diam)
                    assert 0.0 <= c <= 1.0


# ---------------------------------------------------------------------------
# AutoScrewPlanner: plan_screw
# ---------------------------------------------------------------------------

class TestPlanScrew:
    """Integration tests for single screw planning."""

    def test_plan_screw_left_succeeds(self):
        """Planning a left pedicle screw should produce valid results."""
        ct, mask = _make_bone_cylinder()
        planner = AutoScrewPlanner(ct, mask)
        analysis = _make_analysis()

        result = planner.plan_screw(analysis, "left")

        assert result is not None
        assert result.vertebra_name == "L5"
        assert result.side == "left"
        assert result.length_mm >= planner.MIN_SCREW_LENGTH
        assert result.length_mm <= planner.MAX_SCREW_LENGTH
        assert result.diameter_mm >= planner.MIN_SCREW_DIAMETER
        assert result.diameter_mm <= planner.MAX_SCREW_DIAMETER
        assert result.gertzbein_grade in ("A", "B", "C", "D", "E")
        assert 0.0 <= result.confidence <= 1.0

    def test_plan_screw_right_succeeds(self):
        """Planning a right pedicle screw should produce valid results."""
        ct, mask = _make_bone_cylinder()
        planner = AutoScrewPlanner(ct, mask)
        analysis = _make_analysis()

        result = planner.plan_screw(analysis, "right")

        assert result is not None
        assert result.side == "right"
        assert result.length_mm > 0

    def test_horizontal_upper_endplate_produces_level_sagittal_trajectory(self):
        ct, mask = _make_bone_cylinder()
        planner = AutoScrewPlanner(ct, mask)
        analysis = _make_analysis(
            upper_endplate_normal=np.array([0.0, 0.0, 1.0]),
        )

        result = planner.plan_screw(analysis, "left")

        assert result is not None
        assert result.target_lps[2] == pytest.approx(result.entry_lps[2])
        assert result.craniocaudal_angle == pytest.approx(0.0, abs=0.1)

    def test_missing_upper_endplate_uses_documented_horizontal_fallback(self):
        ct, mask = _make_bone_cylinder()
        planner = AutoScrewPlanner(ct, mask)

        result = planner.plan_screw(_make_analysis(), "left")

        assert result is not None
        assert result.craniocaudal_angle == pytest.approx(0.0, abs=0.1)
        assert any("Upper endplate unavailable" in item for item in result.warnings)

    def test_plan_screw_sacrum_returns_none(self):
        """Sacrum (label 25) should be skipped."""
        ct, mask = _make_bone_cylinder()
        planner = AutoScrewPlanner(ct, mask)
        analysis = _make_analysis(label=25, name="sacrum")

        result = planner.plan_screw(analysis, "left")
        assert result is None

    def test_plan_screw_no_success_returns_none(self):
        """Analysis with success=False should return None."""
        ct, mask = _make_bone_cylinder()
        planner = AutoScrewPlanner(ct, mask)
        analysis = _make_analysis(success=False)

        result = planner.plan_screw(analysis, "left")
        assert result is None

    def test_plan_screw_no_pedicle_data_returns_none(self):
        """Missing pedicle data for requested side should return None."""
        ct, mask = _make_bone_cylinder()
        planner = AutoScrewPlanner(ct, mask)

        vertebra = _make_vertebra()
        analysis = PedicleAnalysisResult(
            vertebra=vertebra,
            left_pedicle_center=None,
            right_pedicle_center=None,
            success=True,
            vertebral_body_center=np.array([30.0, 20.0, 20.0]),
        )

        result = planner.plan_screw(analysis, "left")
        assert result is None

    def test_failed_entry_search_does_not_fabricate_trajectory(self, monkeypatch):
        ct, mask = _make_bone_cylinder()
        planner = AutoScrewPlanner(ct, mask)
        monkeypatch.setattr(planner, "_find_entry_point", lambda *_args: None)

        result = planner.plan_screw(_make_analysis(), "left")

        assert result is None

    def test_short_bone_corridor_does_not_extend_screw_outside_mask(
        self,
        monkeypatch,
    ):
        ct, mask = _make_bone_cylinder()
        planner = AutoScrewPlanner(ct, mask)
        monkeypatch.setattr(
            planner,
            "_find_target_point",
            lambda entry, *_args: entry + np.array([0.0, -10.0, 0.0]),
        )

        result = planner.plan_screw(_make_analysis(), "left")

        assert result is None

    def test_plan_screw_narrow_width_can_use_a_larger_implant(self):
        """A low measured width can still have a wide, contained trajectory."""
        ct, mask = _make_bone_cylinder()
        planner = AutoScrewPlanner(ct, mask)
        analysis = _make_analysis(left_width=3.0, right_width=3.0)

        result = planner.plan_screw(analysis, "left")

        assert result is not None
        assert result.diameter_mm > AutoScrewPlanner.MIN_SCREW_DIAMETER
        assert result.metrics["narrow_pedicle"] is True

    def test_plan_screw_invalid_side_raises(self):
        """Invalid side string should raise ValueError."""
        ct, mask = _make_bone_cylinder()
        planner = AutoScrewPlanner(ct, mask)
        analysis = _make_analysis()

        with pytest.raises(ValueError, match="side must be"):
            planner.plan_screw(analysis, "middle")

    def test_entry_and_target_are_distinct(self):
        """Entry and target points should not be the same."""
        ct, mask = _make_bone_cylinder()
        planner = AutoScrewPlanner(ct, mask)
        analysis = _make_analysis()

        result = planner.plan_screw(analysis, "left")
        assert result is not None
        assert not np.allclose(result.entry_lps, result.target_lps)

    def test_screw_diameter_respects_pedicle_width(self):
        """Diameter follows the fill ratio once the clearance default is 0 mm.

        On this phantom the 4.5 mm legacy screw breaches 1 mm medially (grade
        B), which no accepted-breach setting keeps, so the planned screw steps
        down to a contained 4.0 mm even with grade B accepted.
        """
        ct, mask = _make_bone_cylinder()
        analysis = _make_analysis(left_width=6.0)
        for grade in ("A", "B"):
            planner = AutoScrewPlanner(
                ct, mask, config=PlannerConfig(accepted_breach_grade=grade)
            )
            assert planner._compute_diameter(6.0, analysis.vertebra.name) == (
                pytest.approx(4.5)
            )

            result = planner.plan_screw(analysis, "left")
            assert result is not None
            assert result.diameter_mm == pytest.approx(4.0)
            assert result.metrics["medial_breach_mm"] == 0.0

    def test_diameter_is_reduced_until_trajectory_is_grade_a(self, monkeypatch):
        ct, mask = _make_bone_cylinder()
        planner = AutoScrewPlanner(ct, mask)

        def grade(_entry, _target, diameter, label, **kwargs):
            if diameter > 6.5:
                return GradeResult("C", 2.5, 0.0, label, 450.0, 400.0)
            return GradeResult("A", 0.0, 1.0, label, 450.0, 400.0)

        monkeypatch.setattr(planner._grader, "grade", grade)
        result = planner.plan_screw(_make_analysis(left_width=9.5), "left")

        assert result is not None
        assert result.gertzbein_grade == "A"
        assert result.diameter_mm == pytest.approx(6.5)
        assert any("Diameter reduced" in warning for warning in result.warnings)

    @staticmethod
    def _plan_with_legacy_grade(monkeypatch, config, grade, breach, medial=0.0):
        """Plan a normal-width left side with a controlled single-screw grade."""
        ct, mask = _make_bone_cylinder()
        planner = AutoScrewPlanner(ct, mask, config=config)
        monkeypatch.setattr(
            planner._grader, "grade", lambda *a, **kw: GradeResult(
                grade, breach, 0.0, 27, 450.0, 400.0,
                medial_breach_mm=medial, lateral_breach_mm=breach, craniocaudal_breach_mm=0.0,
            )
        )
        screws = planner.plan_all([_make_analysis(left_width=8.0)], sides="left")
        return screws, planner.skipped_sides

    def test_the_default_never_accepts_a_grade_b_legacy_screw(self, monkeypatch):
        """Owner policy: with nothing contained the side is skipped, not breached."""
        screws, skipped = self._plan_with_legacy_grade(
            monkeypatch, PlannerConfig(mode="legacy"), "B", 1.0
        )
        assert screws == []
        assert skipped and skipped[0][1:] == (
            "left", "no contained left screw diameter in the catalogue"
        )

    @pytest.mark.parametrize("accepted,grade,breach,placed", [
        ("B", "B", 1.0, True),
        ("B", "C", 2.5, False),
        ("C", "C", 3.0, True),
        ("C", "D", 4.5, False),
    ])
    def test_a_legacy_screw_is_accepted_up_to_the_chosen_grade(
        self, monkeypatch, accepted, grade, breach, placed
    ):
        screws, skipped = self._plan_with_legacy_grade(
            monkeypatch, PlannerConfig(mode="legacy", accepted_breach_grade=accepted),
            grade, breach,
        )
        assert (len(screws) == 1) is placed
        if placed:
            assert skipped == []
            assert screws[0].gertzbein_grade == grade
            assert not any("Diameter reduced" in w for w in screws[0].warnings)

    @pytest.mark.parametrize("accepted", ["B", "C"])
    def test_a_legacy_breach_into_the_canal_is_never_accepted(self, monkeypatch, accepted):
        """A grade-B screw is only acceptable when its breach is not medial."""
        screws, skipped = self._plan_with_legacy_grade(
            monkeypatch, PlannerConfig(mode="legacy", accepted_breach_grade=accepted),
            "B", 1.0, medial=1.0,
        )
        assert screws == []
        assert skipped and skipped[0][1] == "left"

    def test_no_body_center_returns_none(self):
        """Missing vertebral body centre should return None."""
        ct, mask = _make_bone_cylinder()
        planner = AutoScrewPlanner(ct, mask)

        vertebra = _make_vertebra()
        analysis = PedicleAnalysisResult(
            vertebra=vertebra,
            left_pedicle_center=np.array([40.0, 37.0, 20.0]),
            left_pedicle_axis=np.array([0.0, -1.0, 0.0]),
            left_pedicle_width=8.0,
            success=True,
            vertebral_body_center=None,
        )

        result = planner.plan_screw(analysis, "left")
        assert result is None


# ---------------------------------------------------------------------------
# AutoScrewPlanner: plan_all
# ---------------------------------------------------------------------------

class TestPlanAll:
    """Test batch planning across multiple vertebrae."""

    def test_plan_all_both_sides(self):
        """plan_all with sides='both' should plan left and right."""
        ct, mask = _make_bone_cylinder()
        planner = AutoScrewPlanner(ct, mask)
        analyses = [_make_analysis()]

        results = planner.plan_all(analyses, sides="both")

        assert len(results) == 2
        sides_returned = {r.side for r in results}
        assert sides_returned == {"left", "right"}

    def test_plan_all_left_only(self):
        """plan_all with sides='left' should only plan left."""
        ct, mask = _make_bone_cylinder()
        planner = AutoScrewPlanner(ct, mask)
        analyses = [_make_analysis()]

        results = planner.plan_all(analyses, sides="left")

        assert len(results) == 1
        assert results[0].side == "left"

    def test_plan_all_multiple_vertebrae(self):
        """Multiple vertebrae should each get planned screws."""
        ct_arr = np.full((80, 60, 60), -1000.0, dtype=np.float32)
        mask_arr = np.zeros((80, 60, 60), dtype=np.uint8)
        for label, z_start in ((27, 10), (28, 45)):
            z_slice = slice(z_start, z_start + 20)
            ct_arr[z_slice, 5:32, 20:40] = 500.0
            mask_arr[z_slice, 5:32, 20:40] = label
            ct_arr[z_slice, 30:45, 35:45] = 500.0
            mask_arr[z_slice, 30:45, 35:45] = label
            ct_arr[z_slice, 30:45, 15:25] = 500.0
            mask_arr[z_slice, 30:45, 15:25] = label
        ct, mask = _make_image(ct_arr), _make_image(mask_arr)
        planner = AutoScrewPlanner(ct, mask)

        analyses = [
            _make_analysis(label=27, name="L5"),
            _make_analysis(
                label=28,
                name="L4",
                left_center=np.array([40.0, 37.0, 55.0]),
                right_center=np.array([20.0, 37.0, 55.0]),
                body_center=np.array([30.0, 18.0, 55.0]),
            ),
        ]

        results = planner.plan_all(analyses, sides="both")

        # 2 vertebrae x 2 sides = 4 screws.
        assert len(results) == 4
        names = {r.vertebra_name for r in results}
        assert names == {"L5", "L4"}

    def test_plan_all_skips_failed_analyses(self):
        """Unsuccessful analyses should be skipped without error."""
        ct, mask = _make_bone_cylinder()
        planner = AutoScrewPlanner(ct, mask)

        analyses = [
            _make_analysis(label=27, name="L5", success=True),
            _make_analysis(label=28, name="L4", success=False),
        ]

        results = planner.plan_all(analyses, sides="left")

        assert len(results) == 1
        assert results[0].vertebra_name == "L5"

    def test_plan_all_invalid_sides_raises(self):
        """Invalid sides string should raise ValueError."""
        ct, mask = _make_bone_cylinder()
        planner = AutoScrewPlanner(ct, mask)

        with pytest.raises(ValueError, match="sides must be"):
            planner.plan_all([], sides="invalid")


class TestSkippedSides:
    """Every path reports the sides it could not place a screw on."""

    @pytest.mark.parametrize("mode", ["legacy", "optimizer"])
    def test_a_side_with_no_pedicle_data_is_reported(self, mode):
        from src.core.planner_config import PlannerConfig

        ct, mask = _make_bone_cylinder()
        planner = AutoScrewPlanner(ct, mask, config=PlannerConfig(mode=mode))
        analysis = _make_analysis()
        analysis.left_pedicle_center = None      # a one-sided coronal miss

        results = planner.plan_all([analysis])

        assert [r.side for r in results] == ["right"]
        assert [(v, s) for v, s, _r in planner.skipped_sides] == [("L5", "left")]
        assert "left" in planner.skipped_sides[0][2]

    @pytest.mark.parametrize("mode", ["legacy", "optimizer"])
    def test_a_failed_analysis_reports_both_sides(self, mode):
        from src.core.planner_config import PlannerConfig

        ct, mask = _make_bone_cylinder()
        planner = AutoScrewPlanner(ct, mask, config=PlannerConfig(mode=mode))

        planner.plan_all([_make_analysis(success=False)])

        assert [(v, s) for v, s, _r in planner.skipped_sides] == [
            ("L5", "left"), ("L5", "right"),
        ]
        assert all("analysis" in reason for _v, _s, reason in planner.skipped_sides)

    @pytest.mark.parametrize("mode", ["legacy", "optimizer"])
    def test_the_sacrum_is_excluded_not_skipped(self, mode):
        """Not planning the sacrum is the policy, not a failure to report."""
        from src.core.planner_config import PlannerConfig

        ct, mask = _make_bone_cylinder(label=25)
        planner = AutoScrewPlanner(ct, mask, config=PlannerConfig(mode=mode))

        results = planner.plan_all([_make_analysis(label=25, name="S1")])

        assert results == []
        assert planner.skipped_sides == []

    def test_a_successful_plan_reports_nothing(self):
        ct, mask = _make_bone_cylinder()
        planner = AutoScrewPlanner(ct, mask)

        results = planner.plan_all([_make_analysis()])

        assert len(results) == 2
        assert planner.skipped_sides == []


# ---------------------------------------------------------------------------
# Helper method tests
# ---------------------------------------------------------------------------

class TestHelperMethods:
    """Tests for internal utility methods."""

    @pytest.mark.parametrize(
        ("safe_length", "expected"),
        [
            (24.9, None),
            (25.0, 25.0),
            (34.9, 30.0),
            (50.0, 50.0),
            (54.9, 50.0),
            (55.0, 55.0),
            (72.0, 55.0),
        ],
    )
    def test_select_standard_length(self, safe_length, expected):
        """The longest catalogue implant fitting the safe corridor wins."""
        ct, mask = _make_bone_cylinder()
        planner = AutoScrewPlanner(ct, mask)
        result = planner._select_standard_length(safe_length)

        if expected is None:
            assert result is None
        else:
            assert result == pytest.approx(expected)

    def test_orient_axis_posterior_already_posterior(self):
        """Axis already pointing +Y should not be flipped."""
        axis = np.array([0.1, 0.9, 0.1])
        result = AutoScrewPlanner._orient_axis_posterior(axis)
        np.testing.assert_array_almost_equal(result, axis)

    def test_orient_axis_posterior_flips_anterior(self):
        """Axis pointing -Y (anterior) should be negated."""
        axis = np.array([0.1, -0.9, 0.1])
        result = AutoScrewPlanner._orient_axis_posterior(axis)
        expected = np.array([-0.1, 0.9, -0.1])
        np.testing.assert_array_almost_equal(result, expected)

    @pytest.mark.parametrize(
        ("level", "pedicle_width", "expected"),
        [
            ("S1", 9.0, 6.5),
            ("L5", 9.0, 6.5),
            ("L3", 9.0, 6.5),
            ("L2", 8.5, 6.0),
            ("L1", 8.5, 6.0),
            ("T12", 8.0, 5.5),
            ("T4", 8.0, 5.5),
        ],
    )
    def test_compute_diameter_uses_level_preference(
        self,
        level,
        pedicle_width,
        expected,
    ):
        ct, mask = _make_bone_cylinder()
        planner = AutoScrewPlanner(ct, mask)

        assert planner._compute_diameter(pedicle_width, level) == pytest.approx(
            expected
        )

    @pytest.mark.parametrize(
        ("level", "pedicle_width", "expected"),
        [
            ("L5", 9.5, 7.0),
            ("L1", 9.0, 6.5),
            ("T8", 8.5, 6.0),
        ],
    )
    def test_compute_diameter_upsizes_only_one_step_for_wide_pedicle(
        self,
        level,
        pedicle_width,
        expected,
    ):
        ct, mask = _make_bone_cylinder()
        planner = AutoScrewPlanner(ct, mask)

        assert planner._compute_diameter(pedicle_width, level) == pytest.approx(
            expected
        )

    def test_compute_diameter_normal(self):
        """Narrow pedicles should reduce below the level preference."""
        ct, mask = _make_bone_cylinder()
        planner = AutoScrewPlanner(ct, mask)

        # min(0.8 * 6.0, 6.0 - 0) = 4.8 -> largest catalogue size at or under it.
        assert planner._compute_diameter(6.0, "L4") == pytest.approx(4.5)

    def test_compute_diameter_falls_back_to_the_minimum(self):
        """A pedicle under the smallest implant still gets the smallest implant."""
        ct, mask = _make_bone_cylinder()
        planner = AutoScrewPlanner(ct, mask)

        assert planner._compute_diameter(5.0, "L4") == pytest.approx(4.0)
        assert planner._compute_diameter(3.5, "T4") == pytest.approx(4.0)
        assert planner._compute_diameter(0.0, "L4") == pytest.approx(4.0)

    def test_compute_diameter_maximum_clamp(self):
        """Very wide pedicle should clamp to MAX_SCREW_DIAMETER."""
        ct, mask = _make_bone_cylinder()
        planner = AutoScrewPlanner(ct, mask)

        assert planner._compute_diameter(15.0, "L5") == pytest.approx(7.0)

    def test_get_hu_at_lps_inside_volume(self):
        """Should return the correct HU value for a point inside."""
        hu_val = 450.0
        ct, mask = _make_bone_cylinder(hu_value=hu_val)
        planner = AutoScrewPlanner(ct, mask)

        # Centre of the body block: (30, 20, 20) in LPS.
        hu = planner._get_hu_at_lps(np.array([30.0, 20.0, 20.0]))
        assert hu is not None
        assert hu == pytest.approx(hu_val)

    def test_get_hu_at_lps_outside_volume(self):
        """Should return None for a point outside the volume."""
        ct, mask = _make_bone_cylinder()
        planner = AutoScrewPlanner(ct, mask)

        hu = planner._get_hu_at_lps(np.array([999.0, 999.0, 999.0]))
        assert hu is None

    def test_is_point_inside_mask_true(self):
        """Point inside the labelled region should return True."""
        ct, mask = _make_bone_cylinder(label=27)
        planner = AutoScrewPlanner(ct, mask)

        inside = planner._is_point_inside_mask(
            np.array([30.0, 20.0, 20.0]), vertebra_label=27,
        )
        assert inside is True

    def test_is_point_inside_mask_false_different_label(self):
        """Point inside volume but wrong label should return False."""
        ct, mask = _make_bone_cylinder(label=27)
        planner = AutoScrewPlanner(ct, mask)

        inside = planner._is_point_inside_mask(
            np.array([30.0, 20.0, 20.0]), vertebra_label=28,
        )
        assert inside is False

    def test_is_point_inside_mask_false_air(self):
        """Point in air (outside bone) should return False."""
        ct, mask = _make_bone_cylinder(label=27)
        planner = AutoScrewPlanner(ct, mask)

        # (5, 5, 5) is outside all painted regions.
        inside = planner._is_point_inside_mask(
            np.array([5.0, 5.0, 5.0]), vertebra_label=27,
        )
        assert inside is False


# ---------------------------------------------------------------------------
# Angle calculation tests
# ---------------------------------------------------------------------------

class TestAngleCalculations:
    """Test convergence and craniocaudal angle computation."""

    def test_pure_anterior_trajectory_zero_convergence(self):
        """Pure anterior trajectory (entry to target along -Y) should
        have near-zero convergence angle."""
        ct, mask = _make_bone_cylinder()
        planner = AutoScrewPlanner(ct, mask)

        entry = np.array([30.0, 40.0, 20.0])
        target = np.array([30.0, 10.0, 20.0])

        angle = planner._compute_convergence_angle(entry, target, "left")
        assert abs(angle) < 1.0  # nearly zero

    def test_convergence_with_medial_direction(self):
        """Trajectory with lateral deviation should produce non-zero angle."""
        ct, mask = _make_bone_cylinder()
        planner = AutoScrewPlanner(ct, mask)

        entry = np.array([40.0, 40.0, 20.0])
        target = np.array([30.0, 10.0, 20.0])

        angle = planner._compute_convergence_angle(entry, target, "left")
        assert angle > 5.0  # noticeable medial convergence

    def test_pure_anterior_trajectory_zero_craniocaudal(self):
        """Pure anterior trajectory should have zero craniocaudal angle."""
        ct, mask = _make_bone_cylinder()
        planner = AutoScrewPlanner(ct, mask)

        entry = np.array([30.0, 40.0, 20.0])
        target = np.array([30.0, 10.0, 20.0])

        angle = planner._compute_craniocaudal_angle(entry, target)
        assert abs(angle) < 1.0

    def test_cranially_directed_screw(self):
        """Screw directed cranially (toward +Z) should have positive angle."""
        ct, mask = _make_bone_cylinder()
        planner = AutoScrewPlanner(ct, mask)

        entry = np.array([30.0, 40.0, 15.0])
        target = np.array([30.0, 10.0, 25.0])

        angle = planner._compute_craniocaudal_angle(entry, target)
        assert angle > 0.0

    def test_craniocaudal_angle_matches_elevation_magnitude(self):
        """A purely sagittal 10 degree rise should report exactly 10 degrees."""
        ct, mask = _make_bone_cylinder()
        planner = AutoScrewPlanner(ct, mask)

        entry = np.array([0.0, 30.0, 0.0])
        target = np.array([
            0.0,
            30.0 - 40.0 * math.cos(math.radians(10.0)),
            40.0 * math.sin(math.radians(10.0)),
        ])

        angle = planner._compute_craniocaudal_angle(entry, target)
        assert angle == pytest.approx(10.0)

    def test_craniocaudal_angle_is_elevation_not_sagittal_projection(self):
        """Convergence must not inflate the reported craniocaudal angle.

        The trajectory below rises 10 degrees above the axial plane while
        converging 20 degrees medially.  Elevation stays 10 degrees; the
        sagittal projection atan2(dz, |dy|) would read ~10.6 degrees.
        """
        ct, mask = _make_bone_cylinder()
        planner = AutoScrewPlanner(ct, mask)

        horizontal = 40.0 * math.cos(math.radians(10.0))
        entry = np.array([20.0, 30.0, 0.0])
        target = np.array([
            20.0 - horizontal * math.sin(math.radians(20.0)),
            30.0 - horizontal * math.cos(math.radians(20.0)),
            40.0 * math.sin(math.radians(10.0)),
        ])

        assert planner._compute_convergence_angle(entry, target, "left") == (
            pytest.approx(20.0)
        )
        angle = planner._compute_craniocaudal_angle(entry, target)
        assert angle == pytest.approx(10.0)
        projected = math.degrees(
            math.atan2(target[2] - entry[2], abs(target[1] - entry[1]))
        )
        assert projected == pytest.approx(10.63, abs=0.02)
        assert angle < projected


# ---------------------------------------------------------------------------
# Delegation to ScrewGrader / shared geometry / sizing constants
# ---------------------------------------------------------------------------

class TestGrading:
    def _cube(self, label=28):
        arr = np.zeros((60, 60, 60), dtype=np.uint8)
        arr[20:40, 20:40, 20:40] = label
        mask = _make_image(arr)
        ct = _make_image(np.where(arr > 0, 350, -50).astype(np.int16))
        return ct, mask

    def test_screw_fully_outside_bone_is_grade_E(self):
        ct, mask = self._cube()
        planner = AutoScrewPlanner(ct, mask)
        grade, breach = planner._evaluate_gertzbein_grade(
            np.array([5.0, 5.0, 30.0]), np.array([5.0, 50.0, 30.0]), 6.5, 28)
        assert grade == "E"
        assert breach >= 6.0

    def test_contained_screw_is_grade_A(self):
        ct, mask = self._cube()
        planner = AutoScrewPlanner(ct, mask)
        grade, breach = planner._evaluate_gertzbein_grade(
            np.array([30.0, 38.0, 30.0]), np.array([30.0, 22.0, 30.0]), 6.0, 28)
        assert (grade, breach) == ("A", 0.0)


class TestSignedConvergence:
    def test_lateral_divergence_is_negative_for_left(self):
        ct, mask = TestGrading()._cube()
        planner = AutoScrewPlanner(ct, mask)
        entry = np.array([10.0, 30.0, 0.0])
        assert planner._compute_convergence_angle(entry, np.array([0.0, 0.0, 0.0]), "left") > 0
        assert planner._compute_convergence_angle(entry, np.array([20.0, 0.0, 0.0]), "left") < 0


class TestDiameterRule:
    def test_diameter_capped_at_80_percent_and_clearance(self):
        ct, mask = TestGrading()._cube()
        planner = AutoScrewPlanner(ct, mask)
        # width 7.0 -> min(0.8*7=5.6, 7-0=7.0) -> floor to the catalogue -> 5.5
        assert planner._compute_diameter(7.0, "L4") == pytest.approx(5.5)
        # width 10 -> min(8.0, 10.0) -> capped by the level preset/automatic max
        assert planner._compute_diameter(10.0, "L4") == pytest.approx(7.0)
        # too narrow for the fill ratio: the smallest implant, never nothing
        assert planner._compute_diameter(5.5, "L4") == pytest.approx(4.0)


class TestPlannerConfig:
    def test_config_changes_sizing(self):
        from src.core.planner_config import PlannerConfig

        ct, mask = TestGrading()._cube()
        strict = AutoScrewPlanner(
            ct, mask, config=PlannerConfig(pedicle_fill_ratio=0.6, wall_clearance_mm=1.5)
        )
        assert strict._compute_diameter(10.0, "L4") == pytest.approx(6.0)  # min(6.0, 7.0) -> 6.0
        short = AutoScrewPlanner(ct, mask, config=PlannerConfig(implant_lengths_mm=(30.0, 35.0)))
        assert short._select_standard_length(60.0) == 35.0
        assert short._select_standard_length(29.0) is None

    def test_diameter_step_down_walks_the_configured_catalogue(self):
        from src.core.planner_config import PlannerConfig

        ct, mask = TestGrading()._cube()
        planner = AutoScrewPlanner(
            ct, mask, config=PlannerConfig(implant_diameters_mm=(4.5, 5.5, 6.5))
        )
        assert planner._candidate_diameters(9.0, "L5", narrow=False) == (6.5, 5.5, 4.5)
        assert planner._candidate_diameters(4.5, "L5", narrow=True) == (6.5, 5.5, 4.5)

    def test_length_limits_read_an_unsorted_catalogue(self):
        from src.core.planner_config import PlannerConfig

        ct, mask = TestGrading()._cube()
        planner = AutoScrewPlanner(
            ct, mask, config=PlannerConfig(implant_lengths_mm=(45.0, 30.0, 55.0, 35.0))
        )
        assert planner.MIN_SCREW_LENGTH == pytest.approx(30.0)
        assert planner.MAX_SCREW_LENGTH == pytest.approx(55.0)

    def test_computed_diameter_is_always_a_catalogue_size(self):
        """An L4 prefers 6.5 mm; a catalogue without it gets the next size down."""
        from src.core.planner_config import PlannerConfig

        ct, mask = TestGrading()._cube()
        planner = AutoScrewPlanner(
            ct, mask, config=PlannerConfig(implant_diameters_mm=(4.0, 5.0, 6.0, 7.0))
        )
        # Width 10 holds 8.0 mm, so the catalogue offers up to 7.0; the 6.5 mm
        # preference snaps down to 6.0, never up to 7.0.
        assert planner._compute_diameter(10.0, "L4") == pytest.approx(6.0)
        # Width 7 holds 5.6 mm: the pedicle, not the preference, limits it.
        assert planner._compute_diameter(7.0, "L4") == pytest.approx(5.0)


class TestGridAlignment:
    """A mask that drifted off the CT grid is resampled, not rejected."""

    def _shifted(self, delta):
        ct, mask = TestGrading()._cube()
        origin = mask.GetOrigin()
        mask.SetOrigin((origin[0], origin[1], origin[2] + delta))
        return ct, mask

    def test_geometry_drift_beyond_tolerance_is_resampled(self):
        ct, mask = self._shifted(0.5)   # half a voxel: same size, different grid
        planner = AutoScrewPlanner(ct, mask)
        assert planner._mask.GetOrigin() == pytest.approx(ct.GetOrigin())
        # The label survived the nearest-neighbour resample, one voxel down.
        arr = sitk.GetArrayFromImage(planner._mask)
        assert (arr == 28).any()

    def test_float32_origin_drift_does_not_resample_or_raise(self):
        ct, mask = TestGrading()._cube()
        ct.SetOrigin((0.0, 0.0, -2300.00012))
        mask.SetOrigin((0.0, 0.0, float(np.float32(-2300.00012))))
        planner = AutoScrewPlanner(ct, mask)
        assert planner._mask is mask   # nothing to repair
        np.testing.assert_array_equal(
            sitk.GetArrayFromImage(planner._mask), sitk.GetArrayFromImage(mask)
        )


class TestScrewMetrics:
    """Every planned screw carries the clinical metric bundle."""

    def test_planned_screw_metrics_populated(self):
        from src.core.pedicle_analyzer import PedicleAnalyzer
        from tests.test_pedicle_analyzer import _make_anatomical_phantom

        # Without the arch: on the arch phantom the only screws were legacy
        # fallbacks breaching 1.4 mm into the canal, which no accepted-breach
        # setting places any more.
        mask = _make_anatomical_phantom(with_arch=False)
        arr = sitk.GetArrayFromImage(mask)
        ct = sitk.GetImageFromArray(np.where(arr > 0, 300, -50).astype(np.int16))
        ct.CopyInformation(mask)
        analyzer = PedicleAnalyzer(mask)
        result = analyzer.analyze_pedicle(analyzer.get_available_vertebrae()[0])
        screws = AutoScrewPlanner(ct, mask).plan_all([result])
        assert screws
        keys = {
            "trajectory_mean_hu", "trajectory_min_hu", "pedicle_mean_hu", "body_mean_hu",
            "trajectory_body_ratio", "min_wall_mm", "heary_direction",
            "facet_grade", "facet_text", "surface_hu_low_pct", "surface_hu_mid_pct",
            "surface_hu_high_pct", "surface_hu_samples",
        }
        assert keys <= set(screws[0].metrics)
        assert screws[0].metrics["facet_grade"] == 0
        assert screws[0].metrics["trajectory_mean_hu"] == pytest.approx(300.0, abs=50.0)
        assert screws[0].metrics["min_wall_mm"] == pytest.approx(screws[0].min_wall_mm)
        # A breach direction is reported exactly when there is a breach.
        heary = screws[0].metrics["heary_direction"]
        if screws[0].breach_mm > 0:
            assert heary in {"medial", "lateral", "anterior", "posterior",
                             "superior", "inferior"}
        else:
            assert heary == "none"


class TestOptimizerMode:
    """The optimiser-backed plan_all must never be worse than the legacy path."""

    def test_not_worse_than_legacy(self):
        from src.core.planner_config import PlannerConfig
        from tests.test_trajectory_optimizer import _setup

        ct, mask, analysis = _setup()
        legacy = AutoScrewPlanner(ct, mask, config=PlannerConfig(mode="legacy")).plan_all([analysis])
        optim = AutoScrewPlanner(ct, mask, config=PlannerConfig(mode="optimizer")).plan_all([analysis])
        order = "ABCDE"
        for side in ("left", "right"):
            before = next(s for s in legacy if s.side == side)
            after = next(s for s in optim if s.side == side)
            assert order.index(after.gertzbein_grade) <= order.index(before.gertzbein_grade)
            assert after.metrics["min_wall_mm"] >= before.metrics["min_wall_mm"] - 0.5
            assert "score" in after.metrics and "rod_misalignment_mm" in after.metrics

    def test_optimizer_screws_carry_score_components_and_clinical_metrics(self):
        from src.core.planner_config import PlannerConfig
        from tests.test_trajectory_optimizer import _setup

        ct, mask, analysis = _setup()
        screws = AutoScrewPlanner(ct, mask, config=PlannerConfig(mode="optimizer")).plan_all([analysis])
        assert screws
        for screw in screws:
            assert {"safety", "density", "length", "endplate", "centering"} <= set(
                screw.metrics["score_components"]
            )
            # The shared metadata path from plan_screw must still be applied.
            assert {"trajectory_mean_hu", "pedicle_mean_hu", "min_wall_mm",
                    "heary_direction", "facet_grade"} <= set(screw.metrics)
            assert screw.metrics["min_wall_mm"] == pytest.approx(screw.min_wall_mm)

    def test_legacy_mode_matches_plan_screw(self):
        from src.core.planner_config import PlannerConfig

        ct, mask = _make_bone_cylinder()
        planner = AutoScrewPlanner(ct, mask, config=PlannerConfig(mode="legacy"))
        analysis = _make_analysis()
        batch = planner.plan_all([analysis], sides="left")
        direct = planner.plan_screw(analysis, "left")
        assert len(batch) == 1
        assert np.allclose(batch[0].entry_lps, direct.entry_lps)
        assert np.allclose(batch[0].target_lps, direct.target_lps)
        assert batch[0].diameter_mm == direct.diameter_mm

    def test_infeasible_optimizer_falls_back_to_legacy(self, monkeypatch):
        from src.core import auto_screw_planner as module
        from src.core.planner_config import PlannerConfig

        ct, mask = _make_bone_cylinder()
        planner = AutoScrewPlanner(ct, mask, config=PlannerConfig(mode="optimizer"))
        monkeypatch.setattr(module, "optimize_screw", lambda *a, **k: [])

        results = planner.plan_all([_make_analysis()], sides="left")

        assert len(results) == 1
        assert "Optimizer found no feasible trajectory; legacy planner used" in results[0].warnings

    def test_construct_pool_is_wide_enough_to_move_angles(self):
        """10 near-identical bests cannot harmonise anything; the pool is 40."""
        from src.core import auto_screw_planner as module

        assert module._CONSTRUCT_TOP_K == 40


# ---------------------------------------------------------------------------
# Construct alignment metrics and summary
# ---------------------------------------------------------------------------

def _alignment_screw(vertebra_name, side, convergence_angle, **overrides):
    """A PlannedScrew carrying only what the construct stamping reads."""
    defaults = dict(
        vertebra_name=vertebra_name,
        side=side,
        entry_lps=np.array([20.0, 30.0, 0.0]),
        target_lps=np.array([20.0, -10.0, 0.0]),
        length_mm=40.0,
        diameter_mm=6.0,
        convergence_angle=float(convergence_angle),
        craniocaudal_angle=0.0,
        mean_bone_density=400.0,
        min_bone_density=200.0,
        gertzbein_grade="A",
        confidence=0.8,
    )
    defaults.update(overrides)
    return PlannedScrew(**defaults)


class TestConstructAlignmentMetrics:
    def test_stamping_records_deviation_and_side_spread(self):
        screws = [
            _alignment_screw("L3", "left", 5.0),
            _alignment_screw("L4", "left", 10.0),
            _alignment_screw("L5", "left", 15.0),
        ]

        AutoScrewPlanner._stamp_construct_alignment(screws)

        assert [s.metrics["convergence_deviation_deg"] for s in screws] == pytest.approx(
            [-5.0, 0.0, 5.0]
        )
        for screw in screws:
            assert screw.metrics["convergence_spread_deg"] == pytest.approx(
                math.sqrt(50.0 / 3.0)
            )

    def test_stamping_leaves_the_sacral_screw_without_a_deviation(self):
        screws = [
            _alignment_screw("L4", "left", 10.0),
            _alignment_screw("L5", "left", 10.0),
            _alignment_screw("S1", "left", 40.0),
        ]

        AutoScrewPlanner._stamp_construct_alignment(screws)

        assert "convergence_deviation_deg" not in screws[2].metrics
        assert screws[2].metrics["convergence_spread_deg"] == pytest.approx(0.0)

    def test_stamping_keeps_the_two_sides_apart(self):
        screws = [
            _alignment_screw("L4", "left", 10.0),
            _alignment_screw("L5", "left", 10.0),
            _alignment_screw("L4", "right", 5.0),
            _alignment_screw("L5", "right", 25.0),
        ]

        AutoScrewPlanner._stamp_construct_alignment(screws)

        assert screws[0].metrics["convergence_spread_deg"] == pytest.approx(0.0)
        assert screws[2].metrics["convergence_spread_deg"] == pytest.approx(10.0)


class TestConstructSummary:
    def test_summary_reports_rod_fit_and_convergence_for_both_sides(self):
        from src.core.auto_screw_planner import construct_summary

        screws = [
            _alignment_screw(
                "L4", "left", 10.0,
                metrics={"rod_misalignment_mm": 1.24, "convergence_spread_deg": 2.81},
            ),
            _alignment_screw(
                "L4", "right", 10.0,
                metrics={"rod_misalignment_mm": 0.92, "convergence_spread_deg": 3.44},
            ),
        ]

        assert construct_summary(screws) == (
            "Construct: rod fit 1.2 mm (L), 0.9 mm (R) "
            "· convergence spread 2.8° (L), 3.4° (R)"
        )

    def test_summary_names_only_the_sides_that_have_screws(self):
        from src.core.auto_screw_planner import construct_summary

        screws = [
            _alignment_screw(
                "L4", "left", 10.0,
                metrics={"rod_misalignment_mm": 1.24, "convergence_spread_deg": 2.81},
            )
        ]

        summary = construct_summary(screws)

        assert summary == "Construct: rod fit 1.2 mm (L) · convergence spread 2.8° (L)"
        assert "(R)" not in summary

    def test_summary_is_empty_without_construct_metrics(self):
        from src.core.auto_screw_planner import construct_summary

        assert construct_summary([_alignment_screw("L4", "left", 10.0)]) == ""
        assert construct_summary([]) == ""


class TestPlanAllProgressAndCancel:
    """``plan_all`` narrates each ``(level, side)`` and can stop between them."""

    def _planner(self, mode):
        from src.core.planner_config import PlannerConfig

        ct, mask = _make_bone_cylinder()
        return AutoScrewPlanner(ct, mask, config=PlannerConfig(mode=mode))

    @pytest.mark.parametrize("mode", ["legacy", "optimizer"])
    def test_progress_reports_one_message_per_level_and_side(self, mode):
        planner = self._planner(mode)
        messages = []

        planner.plan_all([_make_analysis()], progress=messages.append)

        assert messages == [
            "Planning L5 left (1/2)…",
            "Planning L5 right (2/2)…",
        ]
        assert planner.last_run_cancelled is False
        assert planner.skipped_sides == []

    @pytest.mark.parametrize("mode", ["legacy", "optimizer"])
    def test_cancel_after_the_first_side_returns_a_partial_construct(self, mode):
        planner = self._planner(mode)
        analysis = _make_analysis()
        full = planner.plan_all([analysis])
        assert len(full) == 2

        asked = []

        def cancel():
            asked.append(True)
            return len(asked) > 1

        partial = planner.plan_all([analysis], cancel=cancel)

        assert [s.side for s in partial] == ["left"]
        assert planner.last_run_cancelled is True

    @pytest.mark.parametrize("mode", ["legacy", "optimizer"])
    def test_last_run_cancelled_resets_on_the_next_run(self, mode):
        planner = self._planner(mode)
        analysis = _make_analysis()
        planner.plan_all([analysis], cancel=lambda: True)
        assert planner.last_run_cancelled is True

        planner.plan_all([analysis])

        assert planner.last_run_cancelled is False


class TestNarrowPedicle:
    """A narrow or untrustworthy width is a finding, never a reason to skip."""

    def test_a_flagged_width_no_longer_drops_the_side(self):
        from src.core.auto_screw_planner import AutoScrewPlanner
        from src.core.pedicle_analyzer import PedicleAnalyzer
        from src.core.planner_config import PlannerConfig
        from tests.test_pedicle_analyzer import _make_narrow_corridor_phantom

        mask = _make_narrow_corridor_phantom(label=29)  # L3
        arr = sitk.GetArrayFromImage(mask)
        ct = sitk.GetImageFromArray(np.where(arr > 0, 400, -50).astype(np.int16))
        ct.CopyInformation(mask)
        analyzer = PedicleAnalyzer(mask)
        analysis = analyzer.analyze_pedicle(analyzer.get_available_vertebrae()[0])
        assert analysis.width_flags["left"] == "implausible"

        planner = AutoScrewPlanner(ct, mask, config=PlannerConfig(mode="legacy"))
        planner.plan_all([analysis])

        reasons = [reason for _name, _side, reason in planner.skipped_sides]
        assert not any("too narrow" in reason for reason in reasons)
        assert not any("width uncertain" in reason for reason in reasons)

    def test_a_planned_screw_on_a_flagged_side_carries_both_warnings(self):
        from src.core.auto_screw_planner import (
            WIDTH_UNCERTAIN_SCREW_WARNING,
            AutoScrewPlanner,
        )

        ct, mask = _make_bone_cylinder()
        analysis = _make_analysis(left_width=8.0)
        analysis.width_flags["left"] = "implausible"
        planner = AutoScrewPlanner(ct, mask)

        screw = planner.plan_screw(analysis, "left")

        assert screw is not None
        assert WIDTH_UNCERTAIN_SCREW_WARNING in screw.warnings
        # An untrustworthy measurement uses the wider narrow search.
        assert screw.diameter_mm > 4.0
        assert screw.metrics["narrow_pedicle"] is True

    def test_a_flagged_width_is_not_described_as_narrow(self):
        """The gate flags a width outside its band in either direction.

        An implausibly *wide* side used to produce "Narrow pedicle (24.0 mm):
        4.0 mm screw is 17 % of the width" -- a sentence that contradicts its
        own number. The width uncertainty warning describes this case.
        """
        from src.core.auto_screw_planner import (
            NARROW_PEDICLE_WARNING_PREFIX,
            WIDTH_UNCERTAIN_SCREW_WARNING,
            AutoScrewPlanner,
        )

        ct, mask = _make_bone_cylinder()
        analysis = _make_analysis(left_width=24.0)
        analysis.width_flags["left"] = "implausible"
        planner = AutoScrewPlanner(ct, mask)

        screw = planner.plan_screw(analysis, "left")

        assert screw is not None
        assert screw.metrics["width_uncertain"] is True
        assert not any(
            warning.startswith(NARROW_PEDICLE_WARNING_PREFIX)
            for warning in screw.warnings
        )
        # Stated once, and first: it is why the screw looks the way it does.
        assert screw.warnings[0] == WIDTH_UNCERTAIN_SCREW_WARNING
        assert screw.warnings.count(WIDTH_UNCERTAIN_SCREW_WARNING) == 1

    def test_a_trusted_narrow_width_still_quotes_itself(self):
        """The narrow note is only retired for widths that were not believed."""
        from src.core.auto_screw_planner import (
            NARROW_PEDICLE_WARNING_PREFIX,
            AutoScrewPlanner,
        )

        ct, mask = _make_bone_cylinder()
        analysis = _make_analysis(left_width=4.5)
        planner = AutoScrewPlanner(ct, mask)

        screw = planner.plan_screw(analysis, "left")

        assert screw is not None
        assert screw.metrics["width_uncertain"] is False
        assert screw.warnings[0].startswith(NARROW_PEDICLE_WARNING_PREFIX)

    def test_a_narrow_width_warning_reports_the_selected_screw(self):
        from src.core.auto_screw_planner import AutoScrewPlanner
        from src.core.planner_config import PlannerConfig

        ct, mask = _make_bone_cylinder()
        analysis = _make_analysis(left_width=4.5, right_width=4.5)
        planner = AutoScrewPlanner(ct, mask, config=PlannerConfig(mode="legacy"))

        screws = planner.plan_all([analysis], sides="left")

        assert planner.skipped_sides == []
        assert len(screws) == 1
        screw = screws[0]
        assert screw.diameter_mm > 4.0
        assert screw.metrics["narrow_pedicle"] is True
        assert screw.metrics["pedicle_width_mm"] == pytest.approx(4.5)
        fill = 100.0 * screw.diameter_mm / 4.5
        assert screw.warnings[0] == (
            f"Narrow pedicle (4.5 mm): {screw.diameter_mm:.1f} mm screw is "
            f"{fill:.0f} % of the measured width — verify on CT"
        )

    def test_a_normal_side_is_not_marked_narrow(self):
        from src.core.auto_screw_planner import AutoScrewPlanner

        ct, mask = _make_bone_cylinder()
        planner = AutoScrewPlanner(ct, mask)

        screw = planner.plan_screw(_make_analysis(left_width=8.0), "left")

        assert screw is not None
        assert screw.metrics["narrow_pedicle"] is False
        assert screw.metrics["pedicle_width_mm"] == pytest.approx(8.0)
        assert not any(w.startswith("Narrow pedicle") for w in screw.warnings)

    def test_the_narrow_threshold_is_configurable(self):
        from src.core.auto_screw_planner import AutoScrewPlanner
        from src.core.planner_config import PlannerConfig

        ct, mask = _make_bone_cylinder()
        analysis = _make_analysis(left_width=6.0)
        relaxed = AutoScrewPlanner(ct, mask)
        strict = AutoScrewPlanner(
            ct, mask, config=PlannerConfig(narrow_pedicle_mm=7.0)
        )

        assert relaxed._is_narrow_side(analysis, "left") is False
        assert strict._is_narrow_side(analysis, "left") is True

    def test_a_graded_screw_records_the_directional_breach(self):
        from src.core.auto_screw_planner import AutoScrewPlanner

        ct, mask = _make_bone_cylinder()
        planner = AutoScrewPlanner(ct, mask)

        screw = planner.plan_screw(_make_analysis(), "left")

        assert screw is not None
        for key in (
            "medial_breach_mm", "lateral_breach_mm",
            "craniocaudal_breach_mm", "medial_wall_mm",
        ):
            assert isinstance(screw.metrics[key], float)
        assert screw.metrics["medial_breach_mm"] <= screw.breach_mm + 1e-9

    def test_the_legacy_path_slides_a_narrow_entry_off_the_medial_wall(self):
        """C1: never skip for width, but never hand the canal a screw either.

        The analysed axis runs down the medial edge of this corridor, so the
        4.0 mm narrow implant placed on it hangs into the canal.  The legacy
        path must try the lateral entry shifts before it accepts that.
        """
        from src.core.auto_screw_planner import AutoScrewPlanner

        ct, mask = _make_thin_medial_wall_phantom()
        analysis = _make_analysis(
            left_center=np.array([40.0, 37.0, 20.0]),
            body_center=np.array([40.0, 18.0, 20.0]),
            left_width=4.5,                     # below the 5.0 mm narrow threshold
        )
        planner = AutoScrewPlanner(
            ct, mask, config=PlannerConfig(mode="legacy", implant_diameters_mm=(4.0,)),
        )
        on_axis = planner._grader.grade(
            np.array([40.0, 44.5, 20.0]), np.array([40.0, 9.5, 20.0]),
            4.0, label=27, side="left",
        )
        assert on_axis is not None and on_axis.medial_breach_mm > 0.0, (
            "the phantom must breach medially on the unshifted entry"
        )

        screw = planner.plan_screw(analysis, "left")

        assert screw is not None
        assert screw.metrics["narrow_pedicle"] is True
        assert screw.diameter_mm == pytest.approx(4.0)
        assert screw.metrics["medial_breach_mm"] == 0.0
        assert screw.entry_lps[0] > 40.0        # slid laterally, away from the canal
        assert any(
            w.startswith("Entry moved") and "medial wall" in w for w in screw.warnings
        )

    def test_a_narrow_entry_that_already_clears_the_canal_is_left_alone(self):
        """The shift search must be a no-op when the axis entry is already clean."""
        from src.core.auto_screw_planner import AutoScrewPlanner

        ct, mask = _make_bone_cylinder()
        analysis = _make_analysis(left_width=4.5)
        planner = AutoScrewPlanner(
            ct, mask, config=PlannerConfig(mode="legacy", implant_diameters_mm=(4.0,)),
        )

        screw = planner.plan_screw(analysis, "left")

        assert screw is not None
        assert screw.metrics["medial_breach_mm"] == 0.0
        assert not any(w.startswith("Entry moved") for w in screw.warnings)

    @staticmethod
    def _uncontained_narrow_case():
        """A narrow left side whose best lateral shift still breaches medially."""
        ct, mask = _make_thin_medial_wall_phantom(lateral_edge=41)
        analysis = _make_analysis(
            left_center=np.array([40.0, 37.0, 20.0]),
            # The corridor is left of the midline but too thin for the screw.
            body_center=np.array([38.0, 18.0, 20.0]),
            left_width=4.5,
        )
        return ct, mask, analysis

    @pytest.mark.parametrize("mode", ["legacy", "optimizer"])
    def test_an_uncontained_narrow_side_is_not_placed_by_default(self, mode):
        """Owner policy: no uncontained narrow screw unless the user opts in."""
        from src.core.auto_screw_planner import AutoScrewPlanner

        ct, mask, analysis = self._uncontained_narrow_case()
        planner = AutoScrewPlanner(ct, mask, config=PlannerConfig(mode=mode))
        assert planner.config.place_uncontained_narrow is False

        screws = planner.plan_all([analysis], sides="left")

        assert screws == []
        assert len(planner.skipped_sides) == 1
        name, side, reason = planner.skipped_sides[0]
        assert side == "left"
        assert reason.startswith("narrow left pedicle: no contained trajectory")
        assert "medial breach" in reason and reason.endswith("not placed")

    def test_the_opt_in_cannot_place_a_medial_breach(self):
        """The opt-in cannot bypass the medial wall check."""
        ct, mask, analysis = self._uncontained_narrow_case()
        planner = AutoScrewPlanner(
            ct, mask,
            config=PlannerConfig(
                mode="legacy", accepted_breach_grade="C", place_uncontained_narrow=True,
            ),
        )

        assert planner.plan_screw(analysis, "left") is None

    @pytest.mark.parametrize("opt_in", [False, True])
    def test_a_contained_narrow_side_is_placed_either_way(self, opt_in):
        from src.core.auto_screw_planner import (
            UNCONTAINED_NARROW_WARNING,
            AutoScrewPlanner,
        )

        ct, mask = _make_bone_cylinder()
        analysis = _make_analysis(left_width=4.5)
        planner = AutoScrewPlanner(
            ct, mask,
            config=PlannerConfig(mode="legacy", place_uncontained_narrow=opt_in),
        )

        screw = planner.plan_screw(analysis, "left")

        assert screw is not None
        assert screw.metrics["narrow_pedicle"] is True
        assert screw.gertzbein_grade in {"A", "B"}
        assert screw.metrics["medial_breach_mm"] == 0.0
        assert UNCONTAINED_NARROW_WARNING not in screw.warnings

    @staticmethod
    def _plan_narrow_with_breaches(monkeypatch, config, grade, medial, lateral, craniocaudal):
        """Plan the contained narrow case with the final grade's figures forced."""
        from src.core.auto_screw_planner import AutoScrewPlanner

        ct, mask = _make_bone_cylinder()
        analysis = _make_analysis(left_width=4.5)
        planner = AutoScrewPlanner(ct, mask, config=config)
        original = planner._finalise_screw

        def forced(*args, **kwargs):
            planned = original(*args, **kwargs)
            planned.gertzbein_grade = grade
            planned.breach_mm = max(medial, lateral, craniocaudal)
            planned.metrics["medial_breach_mm"] = medial
            planned.metrics["lateral_breach_mm"] = lateral
            planned.metrics["craniocaudal_breach_mm"] = craniocaudal
            return planned

        monkeypatch.setattr(planner, "_finalise_screw", forced)
        screws = planner.plan_all([analysis], sides="left")
        return screws, planner.skipped_sides

    def test_the_opt_in_places_a_grade_b_craniocaudal_breach_at_minimum_diameter(self, monkeypatch):
        from src.core.auto_screw_planner import UNCONTAINED_NARROW_WARNING

        screws, skipped = self._plan_narrow_with_breaches(
            monkeypatch,
            PlannerConfig(
                mode="legacy", accepted_breach_grade="B", place_uncontained_narrow=True,
                implant_diameters_mm=(5.0, 4.0),
            ),
            grade="B", medial=0.0, lateral=0.0, craniocaudal=1.0,
        )

        screw, = screws
        assert skipped == []
        assert screw.diameter_mm == 4.0
        assert screw.gertzbein_grade == "B"
        assert screw.metrics["craniocaudal_breach_mm"] == 1.0
        assert UNCONTAINED_NARROW_WARNING in screw.warnings

    @pytest.mark.parametrize("accepted,lateral,placed", [
        ("A", 0.0, True),
        ("A", 0.5, False),
        ("B", 1.5, True),
        ("B", 2.0, False),          # exactly 2.0 mm grades C
        ("B", 2.5, False),
        ("C", 2.0, True),
        ("C", 3.0, True),
        ("C", 4.0, False),          # exactly 4.0 mm grades D
        ("C", 4.5, False),
    ])
    def test_a_narrow_lateral_breach_is_placed_only_within_the_accepted_grade(
        self, monkeypatch, accepted, lateral, placed
    ):
        """The legacy gate accepts what the optimiser's narrow rule accepts."""
        from src.core.screw_grading import ScrewGrader

        screws, skipped = self._plan_narrow_with_breaches(
            monkeypatch,
            PlannerConfig(mode="legacy", accepted_breach_grade=accepted),
            grade=ScrewGrader.grade_from_breach(lateral),
            medial=0.0, lateral=lateral, craniocaudal=0.0,
        )
        if placed:
            assert len(screws) == 1 and skipped == []
        else:
            assert screws == []
            (_, side, reason), = skipped
            assert side == "left"
            assert f"lateral breach {lateral:.1f} mm" in reason
            assert reason.endswith("not placed")

    @pytest.mark.parametrize("accepted", ["A", "B", "C"])
    @pytest.mark.parametrize(
        "medial,craniocaudal,figure",
        [(0.5, 0.0, "medial breach 0.5 mm"), (0.0, 1.0, "craniocaudal breach 1.0 mm")],
    )
    def test_a_narrow_medial_or_craniocaudal_breach_is_never_placed(
        self, monkeypatch, accepted, medial, craniocaudal, figure
    ):
        screws, skipped = self._plan_narrow_with_breaches(
            monkeypatch, PlannerConfig(mode="legacy", accepted_breach_grade=accepted),
            grade="B", medial=medial, lateral=0.0, craniocaudal=craniocaudal,
        )
        assert screws == []
        (_, side, reason), = skipped
        assert side == "left"
        assert figure in reason and reason.endswith("not placed")

    def test_a_shift_re_seats_on_the_cortex_of_a_sloped_lamina(self):
        """C1 fix: a shift re-seats with ``_find_entry_point``, not a translate.

        On the sloped corridor of ``_make_sloped_lamina_phantom``, translating
        the already-seated unshifted entry sideways lands it in the air past
        the receded cortex at every one of the three lateral shifts -- the bug
        this fix corrects.  Re-seating each shift on the pedicle centre with
        ``_find_entry_point`` finds the real surface instead, and the
        resulting trajectory clears the medial wall with no breach anywhere.
        """
        from src.core.auto_screw_planner import AutoScrewPlanner

        ct, mask = _make_sloped_lamina_phantom()
        planner = AutoScrewPlanner(ct, mask, config=PlannerConfig(mode="legacy"))
        label = 27
        pedicle_center = np.array([40.0, 37.0, 20.0])
        oriented_axis = np.array([0.0, 1.0, 0.0])
        body_center = np.array([40.0, 18.0, 20.0])
        diameter = 4.0

        entry = planner._find_entry_point(pedicle_center, oriented_axis, label)
        assert entry is not None
        lateral = planner._lateral_direction(oriented_axis, "left")
        assert lateral is not None

        for shift in (1.0, 2.0, 3.0):
            translated = entry + lateral * shift
            assert not planner._is_point_inside_mask(translated, label), (
                "the phantom must put a naive lateral translate off the cortex"
            )

        target = planner._find_best_target(
            entry, oriented_axis, body_center, label, diameter, None, side="left"
        )
        assert target is not None
        on_axis = planner._grader.grade(
            entry, target, diameter, label=label, side="left"
        )
        assert on_axis is not None and on_axis.medial_breach_mm > 0.0, (
            "the phantom must breach medially on the unshifted entry"
        )

        new_entry, new_target, shift_used = planner._least_medial_entry(
            "left", entry, target, oriented_axis, pedicle_center, body_center,
            label, diameter, None,
        )

        assert shift_used == pytest.approx(3.0)
        result = planner._grader.grade(
            new_entry, new_target, diameter, label=label, side="left"
        )
        assert result is not None
        assert result.breach_mm == 0.0
        assert result.medial_breach_mm == 0.0

    def test_no_planner_path_still_says_too_narrow(self):
        """The width-based skip is gone from the product; nothing may put it back."""
        import pathlib

        source = pathlib.Path(__file__).resolve().parent.parent / "src"
        offenders = sorted(
            str(path.relative_to(source))
            for path in source.rglob("*.py")
            if "too narrow" in path.read_text(encoding="utf-8")
        )

        assert offenders == []


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


class TestEndplateOptionAndMetric:
    """The endplate trajectory is switchable, and always measured."""

    _NORMAL_10_DEG = np.array([0.0, math.sin(math.radians(10.0)), math.cos(math.radians(10.0))])

    def test_endplate_parallel_on_tilts_the_trajectory_and_reads_zero(self):
        ct, mask = _make_bone_cylinder()
        planner = AutoScrewPlanner(ct, mask, config=PlannerConfig(mode="legacy"))
        analysis = _make_analysis(upper_endplate_normal=self._NORMAL_10_DEG)

        result = planner.plan_screw(analysis, "left")

        assert result is not None
        # Measured on this phantom today: craniocaudal +9.64, endplate -0.36.
        assert result.craniocaudal_angle > 3.0          # aimed up along the endplate
        assert result.metrics["endplate_angle_deg"] == pytest.approx(0.0, abs=2.0)

    def test_endplate_parallel_off_keeps_the_trajectory_horizontal(self):
        ct, mask = _make_bone_cylinder()
        planner = AutoScrewPlanner(
            ct, mask, config=PlannerConfig(mode="legacy", endplate_parallel=False)
        )
        analysis = _make_analysis(upper_endplate_normal=self._NORMAL_10_DEG)

        result = planner.plan_screw(analysis, "left")

        assert result is not None
        assert result.target_lps[2] == pytest.approx(result.entry_lps[2])
        assert result.craniocaudal_angle == pytest.approx(0.0, abs=0.1)
        # The metric is a measurement, not a setting: it is still recorded, and
        # it now says the screw is 10 degrees caudal of the endplate.
        assert result.metrics["endplate_angle_deg"] == pytest.approx(-10.0, abs=0.5)

    def test_endplate_parallel_off_does_not_claim_the_endplate_was_unavailable(self):
        ct, mask = _make_bone_cylinder()
        planner = AutoScrewPlanner(
            ct, mask, config=PlannerConfig(mode="legacy", endplate_parallel=False)
        )

        result = planner.plan_screw(_make_analysis(), "left")

        assert result is not None
        assert not any("Upper endplate unavailable" in w for w in result.warnings)

    def test_metric_is_absent_when_the_endplate_is_unknown(self):
        ct, mask = _make_bone_cylinder()
        planner = AutoScrewPlanner(ct, mask, config=PlannerConfig(mode="legacy"))

        result = planner.plan_screw(_make_analysis(), "left")

        assert result is not None
        assert "endplate_angle_deg" not in result.metrics

    def test_rough_endplate_fit_warning_reaches_the_screw(self):
        ct, mask = _make_bone_cylinder()
        planner = AutoScrewPlanner(ct, mask, config=PlannerConfig(mode="legacy"))
        analysis = _make_analysis(upper_endplate_normal=self._NORMAL_10_DEG)
        analysis.endplate_fit_rmse_mm = 2.3

        result = planner.plan_screw(analysis, "left")

        assert result is not None
        assert endplate_fit_warning(2.3) in result.warnings

    def test_a_tight_endplate_fit_says_nothing(self):
        ct, mask = _make_bone_cylinder()
        planner = AutoScrewPlanner(ct, mask, config=PlannerConfig(mode="legacy"))
        analysis = _make_analysis(upper_endplate_normal=self._NORMAL_10_DEG)
        analysis.endplate_fit_rmse_mm = 0.4

        result = planner.plan_screw(analysis, "left")

        assert result is not None
        assert not any("Upper endplate fit is rough" in w for w in result.warnings)

    def test_a_fit_under_three_millimetres_is_still_its_own_reference(self):
        """2.3 mm is rough enough to warn about, but not untrusted (< 3.0 mm)."""
        ct, mask = _make_bone_cylinder()
        planner = AutoScrewPlanner(ct, mask, config=PlannerConfig(mode="legacy"))
        analysis = _make_analysis(upper_endplate_normal=self._NORMAL_10_DEG)
        analysis.endplate_fit_rmse_mm = 2.3

        result = planner.plan_screw(analysis, "left")

        assert result is not None
        assert result.metrics["endplate_reference"] == "own"
        assert endplate_fit_warning(2.3) in result.warnings

    def test_a_rough_fit_aims_along_the_neighbour_reference(self):
        ct, mask = _make_bone_cylinder()
        planner = AutoScrewPlanner(ct, mask, config=PlannerConfig(mode="legacy"))
        rough_normal = np.array(
            [0.0, math.sin(math.radians(-12.0)), math.cos(math.radians(-12.0))]
        )
        analysis = _make_analysis(upper_endplate_normal=rough_normal)
        analysis.endplate_fit_rmse_mm = 5.2
        # Pre-resolved, as plan_all would have done over the whole batch: a
        # rough own fit (-12 deg) but a trusted neighbour reference (+10 deg).
        analysis.endplate_reference = ENDPLATE_REFERENCE_NEIGHBOURS
        analysis.reference_endplate_normal = self._NORMAL_10_DEG
        analysis.endplate_reference_levels = ("T12", "L3")

        result = planner.plan_screw(analysis, "left")

        assert result is not None
        assert result.craniocaudal_angle > 3.0
        assert result.metrics["endplate_angle_deg"] == pytest.approx(0.0, abs=2.0)
        assert result.metrics["endplate_reference"] == "neighbours"
        assert result.metrics["endplate_reference_levels"] == "T12, L3"
        assert any(
            w.startswith(ENDPLATE_REFERENCE_WARNING_PREFIX) for w in result.warnings
        )

    def test_a_lone_rough_fit_falls_back_to_horizontal(self):
        """No plan_all batch behind it, and no donor: resolves alone to none."""
        ct, mask = _make_bone_cylinder()
        planner = AutoScrewPlanner(ct, mask, config=PlannerConfig(mode="legacy"))
        analysis = _make_analysis(upper_endplate_normal=self._NORMAL_10_DEG)
        analysis.endplate_fit_rmse_mm = 5.2

        result = planner.plan_screw(analysis, "left")

        assert result is not None
        assert result.craniocaudal_angle == pytest.approx(0.0, abs=0.1)
        assert "endplate_angle_deg" not in result.metrics
        assert analysis.endplate_reference == "none"
        assert endplate_no_reference_warning(5.2) in result.warnings

    def test_plan_all_reads_neighbours_from_the_endplate_context(self):
        ct, mask = _make_bone_cylinder()
        planner = AutoScrewPlanner(ct, mask, config=PlannerConfig(mode="legacy"))
        rough_normal = np.array(
            [0.0, math.sin(math.radians(-12.0)), math.cos(math.radians(-12.0))]
        )
        analysis = _make_analysis(label=27, name="L5", upper_endplate_normal=rough_normal)
        analysis.endplate_fit_rmse_mm = 5.2
        # Label 28 (L4) is one level above L5 -- close enough to donate.
        context = _make_analysis(
            label=28, name="L4", upper_endplate_normal=self._NORMAL_10_DEG
        )
        context.endplate_fit_rmse_mm = 0.5

        results = planner.plan_all([analysis], endplate_context=[context])

        left = next(r for r in results if r.side == "left")
        assert left.metrics["endplate_reference"] == "neighbours"
        assert left.metrics["endplate_reference_levels"] == "L4"

    def test_optimizer_plan_all_aims_along_the_endplate_context(self):
        """The optimizer path must resolve and apply neighbour references too --
        _plan_all_optimized / _screw_from_candidate are a separate code path
        from the legacy one exercised above, with their own metric wiring."""
        ct, mask = _make_bone_cylinder()
        planner = AutoScrewPlanner(ct, mask, config=PlannerConfig(
            mode="optimizer", implant_lengths_mm=(25.0, 30.0),
        ))
        rough_normal = np.array(
            [0.0, math.sin(math.radians(-12.0)), math.cos(math.radians(-12.0))]
        )
        analysis = _make_analysis(label=27, name="L5", upper_endplate_normal=rough_normal)
        analysis.endplate_fit_rmse_mm = 5.2
        # Label 28 (L4) is one level above L5 -- close enough to donate.
        context = _make_analysis(
            label=28, name="L4", upper_endplate_normal=self._NORMAL_10_DEG
        )
        context.endplate_fit_rmse_mm = 0.5

        results = planner.plan_all([analysis], endplate_context=[context])

        assert len(results) == 2
        for screw in results:
            assert "score" in screw.metrics  # proves the optimizer path built it
            assert screw.metrics["endplate_reference"] == "neighbours"
            assert screw.metrics["endplate_reference_levels"] == "L4"
            assert screw.craniocaudal_angle > 3.0
            assert screw.metrics["endplate_angle_deg"] == pytest.approx(0.0, abs=2.0)
            assert any(
                w.startswith(ENDPLATE_REFERENCE_WARNING_PREFIX) for w in screw.warnings
            )

    @pytest.mark.parametrize("rmse", [None, 5.2])
    def test_optimizer_without_a_reference_does_not_claim_a_horizontal_trajectory(
        self, rmse
    ):
        """Only the legacy planner aims a reference-less level horizontally;
        the optimiser searches its sagittal angle around the pedicle axis, so
        its warning has to say that instead."""
        ct, mask = _make_bone_cylinder()
        planner = AutoScrewPlanner(ct, mask, config=PlannerConfig(mode="optimizer"))
        analysis = _make_analysis(
            upper_endplate_normal=None if rmse is None else self._NORMAL_10_DEG
        )
        analysis.endplate_fit_rmse_mm = rmse

        results = planner.plan_all([analysis])

        assert len(results) == 2
        for screw in results:
            assert "score" in screw.metrics  # proves the optimizer path built it
            assert not any("horizontal" in w for w in screw.warnings)
            assert any(NO_REFERENCE_AIM_OPTIMIZER in w for w in screw.warnings)
        if rmse is not None:
            assert endplate_no_reference_warning(
                rmse, NO_REFERENCE_AIM_OPTIMIZER
            ) in results[0].warnings

    def test_endplate_parallel_off_ignores_a_neighbour_reference(self):
        """With aiming disabled the trajectory is deliberately horizontal, so
        the reference resolution -- recorded but not acted on -- must not
        leak neighbour wording onto a screw nothing actually aimed."""
        ct, mask = _make_bone_cylinder()
        planner = AutoScrewPlanner(
            ct, mask, config=PlannerConfig(mode="legacy", endplate_parallel=False)
        )
        rough_normal = np.array(
            [0.0, math.sin(math.radians(-12.0)), math.cos(math.radians(-12.0))]
        )
        analysis = _make_analysis(upper_endplate_normal=rough_normal)
        analysis.endplate_fit_rmse_mm = 5.2
        analysis.endplate_reference = ENDPLATE_REFERENCE_NEIGHBOURS
        analysis.reference_endplate_normal = self._NORMAL_10_DEG
        analysis.endplate_reference_levels = ("T12", "L3")

        result = planner.plan_screw(analysis, "left")

        assert result is not None
        assert endplate_fit_warning(5.2) in result.warnings
        assert not any(
            w.startswith(ENDPLATE_REFERENCE_WARNING_PREFIX) for w in result.warnings
        )
        assert result.target_lps[2] == pytest.approx(result.entry_lps[2])
        assert result.metrics["endplate_reference"] == "neighbours"

    def test_endplate_parallel_off_with_no_reference_keeps_the_rough_fit_wording(self):
        ct, mask = _make_bone_cylinder()
        planner = AutoScrewPlanner(
            ct, mask, config=PlannerConfig(mode="legacy", endplate_parallel=False)
        )
        analysis = _make_analysis(upper_endplate_normal=self._NORMAL_10_DEG)
        analysis.endplate_fit_rmse_mm = 5.2

        result = planner.plan_screw(analysis, "left")

        assert result is not None
        assert analysis.endplate_reference == "none"
        assert endplate_fit_warning(5.2) in result.warnings
        assert endplate_no_reference_warning(5.2) not in result.warnings
        assert result.craniocaudal_angle == pytest.approx(0.0, abs=0.1)

    def test_endplate_parallel_off_with_a_neighbour_reference_and_no_own_fit_says_nothing(
        self,
    ):
        """With aiming off, ``_endplate_warnings`` only ever keeps the
        own-fit rough warning; there is no own fit or RMSE here, so that
        warning is silent. The resolved neighbour reference decided nothing
        about the aim, so it stays silent too, even though it is a trusted
        donor -- with aiming on this same setup would warn "Endplate
        reference: no upper-endplate fit; aimed along T12 and L3 ..."."""
        ct, mask = _make_bone_cylinder()
        planner = AutoScrewPlanner(
            ct, mask, config=PlannerConfig(mode="legacy", endplate_parallel=False)
        )
        analysis = _make_analysis()
        analysis.endplate_reference = ENDPLATE_REFERENCE_NEIGHBOURS
        analysis.reference_endplate_normal = self._NORMAL_10_DEG
        analysis.endplate_reference_levels = ("T12", "L3")

        result = planner.plan_screw(analysis, "left")

        assert result is not None
        assert not any("Upper endplate" in w for w in result.warnings)
        assert not any(
            w.startswith(ENDPLATE_REFERENCE_WARNING_PREFIX) for w in result.warnings
        )


class TestHeadOnTheCortex:
    """Both back-ends put the head on the dorsal cortex and the tip at the margin."""

    @staticmethod
    def _walk_inside(grader, start, direction, label, step=0.25, limit=80.0):
        travelled = 0.0
        while travelled < limit:
            d_out, _ = grader.distances_at_points(
                (start + direction * (travelled + step))[None, :], label
            )
            if d_out[0] > 0.0:
                return travelled
            travelled += step
        return limit

    @pytest.mark.parametrize("mode", ["legacy", "optimizer"])
    def test_the_head_sits_on_the_dorsal_cortex(self, mode):
        from src.core.auto_screw_planner import AutoScrewPlanner
        from src.core.planner_config import PlannerConfig

        ct, mask = _make_bone_cylinder()
        planner = AutoScrewPlanner(ct, mask, config=PlannerConfig(mode=mode))
        screw = planner.plan_all([_make_analysis()], sides="left")[0]
        direction = (screw.target_lps - screw.entry_lps) / screw.length_mm

        behind = self._walk_inside(
            planner._grader, np.asarray(screw.entry_lps), -direction, 27
        )
        assert behind <= 0.5

    def test_the_legacy_screw_reaches_the_anterior_margin(self):
        from src.core.auto_screw_planner import AutoScrewPlanner
        from src.core.planner_config import PlannerConfig

        config = PlannerConfig(mode="legacy")
        ct, mask = _make_bone_cylinder()
        planner = AutoScrewPlanner(ct, mask, config=config)
        screw = planner.plan_all([_make_analysis()], sides="left")[0]
        direction = (screw.target_lps - screw.entry_lps) / screw.length_mm

        ahead = self._walk_inside(
            planner._grader, np.asarray(screw.target_lps), direction, 27
        )
        assert ahead >= config.anterior_margin_mm - 0.5
        assert ahead - 5.0 < config.anterior_margin_mm

    def test_re_seating_never_adds_a_medial_breach(self):
        """Length is never bought with safety: the re-seat is kept only if no worse."""
        from src.core.auto_screw_planner import AutoScrewPlanner
        from src.core.planner_config import PlannerConfig

        ct, mask = _make_bone_cylinder()
        planner = AutoScrewPlanner(ct, mask, config=PlannerConfig(mode="legacy"))
        entry = np.array([40.0, 40.0, 20.0])
        target = np.array([36.0, 15.0, 20.0])

        head, tip = planner._seat_head_and_extend(entry, target, 6.0, 27, "left")

        before = planner._medial_breach_key(entry, target, 6.0, 27, "left")
        after = planner._medial_breach_key(head, tip, 6.0, 27, "left")
        assert after[0] <= before[0] + 1e-9

    @pytest.mark.parametrize("mode", ["legacy", "optimizer"])
    def test_the_screw_tool_re_grades_a_planned_screw_to_the_same_grade(self, mode):
        """Planner and screw tool grade from the cortex by the same rule.

        Otherwise the first drag of a planned screw -- one frame, nothing moved
        -- would re-grade it from its head, count the cortex it sits on as a
        breach, and drop its grade.
        """
        from src.controllers.auto_placement_controller import planned_screw_to_screw
        from src.core.auto_screw_planner import AutoScrewPlanner
        from src.core.planner_config import PlannerConfig
        from src.tools.screw_tool import ScrewTool
        from tests.test_screw_tool import _VolumeManager

        ct, mask = _make_bone_cylinder()
        planner = AutoScrewPlanner(ct, mask, config=PlannerConfig(mode=mode))
        planned = planner.plan_all([_make_analysis()], sides="left")[0]
        tool = ScrewTool(_VolumeManager())
        tool.set_grader(planner._grader)
        screw = planned_screw_to_screw(planned)
        tool.add_screw(screw)

        tool.regrade_all()

        regraded = tool.get_screws()[0]
        assert regraded.grade == planned.gertzbein_grade
        assert regraded.breach_distance == pytest.approx(planned.breach_mm, abs=0.3)

    def test_the_legacy_screw_is_kept_unextended_when_extending_would_breach(self):
        """A trajectory the centreline check cannot see through is left alone.

        ``_longest_length_from`` only samples the centreline, so it is blind to
        the ridge narrowing to 3 mm around a 6 mm shaft. Extending down the
        ridge would breach; the unchanged, already-validated screw must win.
        """
        from src.core.auto_screw_planner import AutoScrewPlanner
        from src.core.planner_config import PlannerConfig

        ct, mask = _make_narrow_ridge_phantom()
        planner = AutoScrewPlanner(ct, mask, config=PlannerConfig(mode="legacy"))
        entry = np.array([30.0, 55.0, 20.0])
        target = np.array([30.0, 35.0, 20.0])
        direction = np.array([0.0, -1.0, 0.0])

        # Precondition: an extension is available -- the centreline check alone
        # sees only bone all the way down the ridge.
        assert planner._longest_length_from(entry, direction, 27) is not None

        head, tip = planner._seat_head_and_extend(entry, target, 6.0, 27, "left")

        assert np.allclose(head, entry, atol=1e-6)
        assert np.allclose(tip, target, atol=1e-6)
        assert planner._medial_breach_key(head, tip, 6.0, 27, "left") == (0.0, 0.0)

    def test_the_legacy_head_is_not_seated_behind_an_unreachable_approach(self):
        """A head re-seated behind an air pocket is unreachable; keep the original head.

        ``seat_on_cortex`` walks back to the first bone surface it meets, which
        is the lamina beyond the air gap -- but the drill cannot cross that gap,
        so ``dorsal_approach_clear`` must reject the re-seated head and the
        original head's tip is extended instead.
        """
        from src.core.auto_screw_planner import AutoScrewPlanner
        from src.core.planner_config import PlannerConfig
        from src.core.trajectory_optimizer import dorsal_approach_clear, seat_on_cortex

        ct, mask = _make_lamina_over_air_phantom()
        planner = AutoScrewPlanner(ct, mask, config=PlannerConfig(mode="legacy"))
        entry = np.array([30.0, 45.0, 20.0])
        target = np.array([30.0, 25.0, 20.0])
        direction = np.array([0.0, -1.0, 0.0])

        # Precondition: seat_on_cortex moves the head onto the lamina, and that
        # head is not dorsally reachable through the intervening air.
        heads, _ = seat_on_cortex(planner._grader, entry[None, :], direction[None, :], 27)
        assert np.allclose(heads[0], [30.0, 49.0, 20.0], atol=1e-6)
        assert not bool(dorsal_approach_clear(planner._grader, heads, direction[None, :], 27)[0])

        head, tip = planner._seat_head_and_extend(entry, target, 6.0, 27, "left")

        assert np.allclose(head, entry, atol=1e-6)
        assert np.allclose(tip, [30.0, 10.0, 20.0], atol=1e-6)

    def test_the_legacy_screw_prefers_the_seated_head_and_longest_tip_when_all_are_equally_safe(
        self,
    ):
        """When nothing is breached either way, prefer the longer, cortex-seated screw.

        Pins the preference order so the fix for the two tests above cannot
        degrade into always keeping the original head or the unchanged screw.
        """
        from src.core.auto_screw_planner import AutoScrewPlanner
        from src.core.planner_config import PlannerConfig

        ct, mask = _make_open_box_phantom()
        planner = AutoScrewPlanner(ct, mask, config=PlannerConfig(mode="legacy"))
        entry = np.array([30.0, 45.0, 20.0])
        target = np.array([30.0, 25.0, 20.0])

        head, tip = planner._seat_head_and_extend(entry, target, 6.0, 27, "left")

        assert np.allclose(head, [30.0, 49.0, 20.0], atol=1e-6)
        assert np.allclose(tip, [30.0, 9.0, 20.0], atol=1e-6)


@pytest.mark.parametrize("retry", ["shorter", "smaller", "exhausted"])
def test_legacy_retries_facet_violation_after_seating(monkeypatch, retry):
    from src.core import auto_screw_planner

    ct, mask = _make_bone_cylinder()
    bone = sitk.GetArrayFromImage(mask)
    bone[10:30, 30:45, 31:45] = 28
    bone[bone == 27] = 28
    mask = sitk.GetImageFromArray(bone)
    planner = auto_screw_planner.AutoScrewPlanner(ct, mask)
    original_seat = planner._seat_head_and_extend
    seated = []
    checked = []

    def record_seating(*args):
        entry, target = original_seat(*args)
        seated.append((entry.copy(), target.copy(), args[2]))
        return entry, target

    def facet_grade(_grader, entry, target, diameter, _label):
        assert seated
        assert all(np.isfinite(entry))
        original_entry, original_target, original_diameter = seated[0]
        length = np.linalg.norm(target - entry)
        if np.array_equal(entry, original_entry):
            sample = (length, diameter)
            if not checked or checked[-1] != sample:
                checked.append(sample)
        if retry == "smaller" and diameter < original_diameter:
            return 0, "no facet contact"
        if retry == "shorter" and length < np.linalg.norm(original_target - original_entry) - 1e-6:
            return 1, "screw abuts the cephalad facet"
        return 2, "screw enters the cephalad facet (≤1 mm)"

    monkeypatch.setattr(planner, "_seat_head_and_extend", record_seating)
    monkeypatch.setattr(auto_screw_planner, "facet_violation_grade", facet_grade)
    monkeypatch.setattr(auto_screw_planner.trajectory_optimizer, "FACET_FALLBACK_KEEP", False)
    analysis = _make_analysis(label=28, name="L4", left_width=10.0)
    screw, reason = planner._plan_screw(analysis, "left")

    if retry == "exhausted":
        assert screw is None
        assert reason == "no left catalogue screw avoids cephalad facet violation"
        return

    assert screw is not None
    assert screw.metrics["facet_grade"] == (0 if retry == "smaller" else 1)
    assert screw.length_mm == pytest.approx(
        min(planner.config.implant_lengths_mm, key=lambda size: abs(size - screw.length_mm))
    )
    assert checked[1][0] < checked[0][0]
    assert checked[1][1] == checked[0][1]
    if retry == "smaller":
        assert screw.diameter_mm < checked[0][1]
        assert any("Diameter reduced" in w and "facet violation" in w for w in screw.warnings)
    else:
        assert screw.diameter_mm == checked[0][1]
        assert screw.length_mm < checked[0][0]
        assert screw.metrics["facet_text"] == "screw abuts the cephalad facet"


def test_legacy_l5_length_uses_the_final_seated_ray(monkeypatch):
    from src.core.auto_screw_planner import AutoScrewPlanner
    from src.core.planner_config import PlannerConfig
    from tests.test_trajectory_optimizer import _l5_length_phantom

    ct, mask, analysis = _l5_length_phantom()
    config = PlannerConfig(anterior_margin_mm=2.0, implant_lengths_mm=(35.0, 40.0, 45.0, 47.5))
    planner = AutoScrewPlanner(ct, mask, config=config)
    entry = np.array([32.0, 54.99, 20.0])
    target = entry - np.array([0.0, 47.5, 0.0])
    monkeypatch.setattr(planner, "_find_entry_point", lambda *_: entry)
    monkeypatch.setattr(planner, "_find_best_target", lambda *_, **__: target)

    screw = planner.plan_screw(analysis, "left")

    assert screw is not None
    np.testing.assert_allclose(screw.entry_lps, entry, atol=0.5)
    assert screw.length_mm == pytest.approx(45.0)
    assert screw.gertzbein_grade == "A"


@pytest.mark.parametrize(("maximum", "first_angle", "expected"), [
    (35.0, -3.7, 20.0),
    (10.0, -3.7, None),
    (10.0, 8.0, 8.0),
])
def test_legacy_s1_filters_existing_rays_and_warns_on_fallback(
    monkeypatch, maximum, first_angle, expected,
):
    from src.core.auto_screw_planner import AutoScrewPlanner
    from src.core.planner_config import PlannerConfig

    bone = np.zeros((45, 75, 70), dtype=np.uint8)
    bone[8:37, 6:62, 8:60] = 26
    mask = sitk.GetImageFromArray(bone)
    ct = sitk.GetImageFromArray(np.where(bone, 450, -50).astype(np.int16))
    planner = AutoScrewPlanner(ct, mask, config=PlannerConfig(max_convergence_deg=maximum))
    analysis = _make_analysis(label=26, name="S1")
    entry = np.array([44.0, 59.0, 20.0])
    monkeypatch.setattr(planner, "_find_entry_point", lambda *_: entry)
    monkeypatch.setattr(planner, "TARGET_LATERAL_OFFSETS", (0.0, 1.0))

    def target_for_anchor(_entry, _axis, anchor, _label):
        angle = np.radians(first_angle if anchor[0] == 30.0 else 20.0)
        return entry + np.array([-np.sin(angle), -np.cos(angle), 0.0]) * 35.0

    monkeypatch.setattr(planner, "_find_target_point", target_for_anchor)

    screw, reason = planner._plan_screw(analysis, "left")

    if expected is None:
        assert screw is None
        assert reason == "no converging trajectory found"
    else:
        assert screw is not None
        assert screw.convergence_angle == pytest.approx(expected)
        if maximum < 20:
            assert any("8.0°" in w and "20° minimum, 10° maximum" in w for w in screw.warnings)
        else:
            assert not any(w.startswith("Convergence window relaxed") for w in screw.warnings)


@pytest.mark.parametrize("keep", [False, True])
def test_legacy_exhausts_seated_alternatives_in_l4_facet_phantom(monkeypatch, keep):
    from src.core import trajectory_optimizer

    monkeypatch.setattr(trajectory_optimizer, "FACET_FALLBACK_KEEP", keep)
    from src.core.auto_screw_planner import AutoScrewPlanner
    from src.core.planner_config import PlannerConfig

    bone = np.zeros((45, 65, 70), dtype=np.uint8)
    bone[8:40, 8:55, 8:60] = 28
    bone[22:32, 53:55, 8:60] = 29
    mask = sitk.GetImageFromArray(bone)
    ct = sitk.GetImageFromArray(np.where(bone, 450, -50).astype(np.int16))
    planner = AutoScrewPlanner(ct, mask, config=PlannerConfig(mode="legacy"))

    screw, reason = planner._plan_screw(_make_analysis(label=28, name="L4"), "left")

    if keep:
        assert screw is not None
        assert screw.metrics["facet_grade"] == 2
        assert screw.gertzbein_grade == "A"
        assert any(w.startswith("Facet violation grade 2") for w in screw.warnings)
    else:
        assert screw is None
        assert reason == "no left catalogue screw avoids cephalad facet violation"


@pytest.mark.parametrize("mode", ["legacy", "optimizer"])
def test_edt_threshold_recovery_uses_old_judgement_but_reports_edt_width(mode):
    from src.core.planner_config import PlannerConfig

    bone = np.zeros((45, 65, 70), np.uint8)
    bone[10:31, 6:30, 12:58] = 28
    bone[19:22, 29:53, 12:58] = 28
    mask = sitk.GetImageFromArray(bone)
    ct = sitk.GetImageFromArray(np.where(bone, 450, -50).astype(np.int16))
    planner = AutoScrewPlanner(
        ct, mask, config=PlannerConfig(mode=mode, accepted_breach_grade="B")
    )
    old = _make_analysis(label=28, name="L4", left_width=5.0)
    edt = _make_analysis(label=28, name="L4", left_width=4.5)
    assert planner.plan_all([old], sides="left")
    assert planner.plan_all([edt], sides="left") == []
    edt.legacy_pedicle_widths["left"] = 5.0

    screws = planner.plan_all([edt], sides="left")

    assert len(screws) == 1
    assert screws[0].metrics["pedicle_width_mm"] == pytest.approx(4.5)
    assert edt.left_pedicle_width == 4.5


def test_legacy_finds_facet_safe_alternate_ray_in_l4_phantom():
    from src.core.breach_classification import facet_violation_grade

    bone = np.zeros((45, 65, 70), dtype=np.uint8)
    bone[8:40, 8:55, 8:60] = 28
    bone[22:32, 43:47, 31:39] = 29
    mask = sitk.GetImageFromArray(bone)
    ct = sitk.GetImageFromArray(np.where(bone, 450, -50).astype(np.int16))
    planner = AutoScrewPlanner(ct, mask)
    analysis = _make_analysis(label=28, name="L4")
    axis = np.array([0.0, 1.0, 0.0])
    entry = planner._find_entry_point(analysis.left_pedicle_center, axis, 28)
    target = planner._find_best_target(entry, axis, analysis.vertebral_body_center, 28, 6.0, side="left")
    head, tip = planner._seat_head_and_extend(entry, target, 6.0, 28, "left")
    assert facet_violation_grade(planner._grader, head, tip, 6.0, 28)[0] == 2

    screw = planner.plan_screw(analysis, "left")

    assert screw is not None
    assert screw.metrics["facet_grade"] <= 1
    assert screw.gertzbein_grade == "A"
    # The phantom's target candidates tie exactly, so the reference angle can
    # differ by platform; compare the whole ray instead.
    assert not (
        np.allclose(screw.entry_lps, head)
        and np.allclose(screw.target_lps, tip)
        and screw.diameter_mm == pytest.approx(6.0)
    )


def test_s1_legacy_finds_a_converging_ray_when_original_search_prefers_divergence():
    bone = np.zeros((45, 76, 75), dtype=np.uint8)
    bone[8:38, 26:63, 6:68] = 26
    mask = sitk.GetImageFromArray(bone)
    hu = np.where(bone, 300, -50)
    hu[:, :, 49:] = np.where(bone[:, :, 49:], 750, -50)
    ct = sitk.GetImageFromArray(hu.astype(np.int16))
    planner = AutoScrewPlanner(ct, mask)
    analysis = _make_analysis(
        label=26, name="S1", left_center=np.array([49.0, 52.0, 20.0]),
        body_center=np.array([38.0, 40.0, 20.0]),
    )
    axis = np.array([0.0, 1.0, 0.0])
    entry = planner._find_entry_point(analysis.left_pedicle_center, axis, 26)
    target = planner._find_best_target(entry, axis, analysis.vertebral_body_center, 26, 6.0, side="left")
    assert planner._compute_convergence_angle(entry, target, "left") < 0.0

    screw = planner.plan_screw(analysis, "left")

    assert screw is not None
    assert 20.0 <= screw.convergence_angle <= 35.0
    assert screw.gertzbein_grade == "A"


@pytest.mark.parametrize("recover_width", [False, True])
def test_optimizer_preserves_width_policy_and_single_diameter_warning(monkeypatch, recover_width):
    from src.core import auto_screw_planner
    from src.core.planner_config import PlannerConfig
    from src.core.trajectory_optimizer import Candidate

    bone = np.zeros((40, 60, 60), dtype=np.uint8)
    bone[8:33, 5:43, 10:50] = 27
    ct, mask = _make_image(np.where(bone, 450, -50).astype(np.int16)), _make_image(bone)
    planner = AutoScrewPlanner(ct, mask, config=PlannerConfig(mode="optimizer"))
    analysis = _make_analysis(left_width=4.5 if recover_width else 8.5)
    if recover_width:
        analysis.legacy_pedicle_widths["left"] = 8.5
    start = np.array([40.0, 42.0, 20.0])
    tip = np.array([31.0, 12.0, 20.0])
    warning = "Diameter reduced from 6.5 to 6.0 mm to meet the convergence window"
    candidate = Candidate(start, tip, np.linalg.norm(tip - start), 6.0, 0, 1, 450, 16.7, 0, 1,
                          warnings=[warning])

    def optimize(*_args, narrow, **_kwargs):
        return [] if narrow else [candidate]

    monkeypatch.setattr(auto_screw_planner, "optimize_screw", optimize)
    screws = planner.plan_all([analysis], sides="left")

    assert len(screws) == 1
    screw = screws[0]
    assert screw.gertzbein_grade == "A"
    assert screw.metrics["pedicle_width_mm"] == analysis.left_pedicle_width
    assert screw.metrics["narrow_pedicle"] is False
    assert not any(w.startswith("Narrow pedicle") for w in screw.warnings)
    assert [w for w in screw.warnings if w.startswith("Diameter reduced ")] == [warning]


def test_optimizer_compares_its_facet_fallback_with_legacy(monkeypatch):
    from src.core import auto_screw_planner
    from src.core.planner_config import PlannerConfig
    from src.core.trajectory_optimizer import Candidate

    ct, mask = _make_bone_cylinder()
    planner = AutoScrewPlanner(ct, mask, config=PlannerConfig(mode="optimizer"))
    analysis = _make_analysis()
    start = np.array([40.0, 42.0, 20.0])
    tip = np.array([31.0, 12.0, 20.0])
    optimizer = Candidate(start, tip, np.linalg.norm(tip - start), 6.0, 0, 1, 450, 16.7, 0, 1,
                          facet_grade=3)
    legacy = _alignment_screw("L5", "left", 22.5, diameter_mm=5.0, metrics={"facet_grade": 2})
    monkeypatch.setattr(auto_screw_planner, "optimize_screw", lambda *a, **k: [optimizer])
    monkeypatch.setattr(
        auto_screw_planner, "facet_violation_grade", lambda *a: (3, "screw penetrates the cephalad facet")
    )

    def plan_legacy(*_args, allow_facet_fallback=True):
        return (legacy, None) if allow_facet_fallback else (None, "no safe facet trajectory")

    monkeypatch.setattr(planner, "_plan_screw", plan_legacy)
    screws = planner.plan_all([analysis], sides="left")

    assert len(screws) == 1
    assert screws[0].metrics["facet_grade"] == 2


def test_legacy_l5_prefers_its_in_window_ray():
    from src.core.planner_config import PlannerConfig

    bone = np.zeros((45, 76, 75), dtype=np.uint8)
    bone[8:38, 26:63, 6:68] = 27
    mask = sitk.GetImageFromArray(bone)
    hu = np.where(bone, 300, -50)
    hu[:, :, 49:] = np.where(bone[:, :, 49:], 750, -50)
    ct = sitk.GetImageFromArray(hu.astype(np.int16))
    planner = AutoScrewPlanner(ct, mask, config=PlannerConfig(mode="legacy"))
    analysis = _make_analysis(
        left_center=np.array([49., 52., 20.]), body_center=np.array([38., 40., 20.]),
    )
    axis = np.array([0., 1., 0.])
    entry = planner._find_entry_point(analysis.left_pedicle_center, axis, 27)
    target = planner._find_best_target(entry, axis, analysis.vertebral_body_center, 27, 6.0, side="left")
    assert planner._compute_convergence_angle(entry, target, "left") < 15.0

    screw = planner.plan_screw(analysis, "left")

    assert screw is not None
    assert 15.0 <= screw.convergence_angle <= 35.0
    assert screw.gertzbein_grade == "A"
    assert not any(w.startswith("Convergence window relaxed") for w in screw.warnings)


def test_legacy_accepts_roundoff_at_configured_angle_maximum(monkeypatch):
    from src.core.planner_config import PlannerConfig

    ct, mask = _make_bone_cylinder()
    planner = AutoScrewPlanner(ct, mask, config=PlannerConfig(max_convergence_deg=35.0))
    analysis = _make_analysis()
    entry = np.array([40., 43., 20.])
    monkeypatch.setattr(
        planner, "_compute_convergence_angle", lambda *_: np.nextafter(35.0, np.inf)
    )

    assert planner._find_best_target(
        entry, analysis.left_pedicle_axis, analysis.vertebral_body_center, 27, 4.0,
        convergence_window=(15.0, 35.0), side="left",
    ) is not None


def test_legacy_compares_validated_facet_fallbacks_across_diameters(monkeypatch):
    from src.core import auto_screw_planner

    bone = np.zeros((45, 65, 70), dtype=np.uint8)
    bone[8:40, 8:55, 8:60] = 28
    mask = sitk.GetImageFromArray(bone)
    ct = sitk.GetImageFromArray(np.where(bone, 450, -50).astype(np.int16))
    planner = AutoScrewPlanner(ct, mask)
    monkeypatch.setattr(
        auto_screw_planner, "facet_violation_grade",
        lambda _grader, _head, _tip, diameter, _label: (
            (3, "screw penetrates the cephalad facet")
            if diameter > 5.0 else (2, "screw enters the cephalad facet (≤1 mm)")
        ),
    )

    screw = planner.plan_screw(_make_analysis(label=28, name="L4"), "left")

    assert screw is not None
    assert screw.metrics["facet_grade"] == 2
    assert screw.diameter_mm <= 5.0
    assert screw.gertzbein_grade == "A"


def test_legacy_checks_prior_width_in_window_before_relaxing(monkeypatch):
    from src.core.planner_config import PlannerConfig

    planner = AutoScrewPlanner(*_make_bone_cylinder(), config=PlannerConfig(mode="legacy"))
    analysis = _make_analysis(left_width=4.5)
    analysis.legacy_pedicle_widths["left"] = 8.5
    outside = _alignment_screw("L5", "left", 8.0)
    recovered = _alignment_screw("L5", "left", 20.0)
    calls = []

    def plan(_analysis, _side, window=None, *, sizing, body_centered, **_kwargs):
        calls.append((sizing.left_pedicle_width, window, body_centered))
        if window is None:
            return outside, None
        return (recovered, None) if sizing.left_pedicle_width == 8.5 else (None, "no match")

    monkeypatch.setattr(planner, "_plan_legacy_screw", plan)

    assert planner.plan_screw(analysis, "left") is recovered
    assert calls == [
        (4.5, (15.0, 35.0), False),
        (4.5, (15.0, 35.0), True),
        (8.5, (15.0, 35.0), False),
    ]


@pytest.mark.parametrize("comparison", ["sweeps", "widths"])
def test_legacy_merges_relaxed_l5_facet_zero_and_one(monkeypatch, comparison):
    bone = np.zeros((45, 65, 70), dtype=np.uint8)
    bone[8:40, 8:55, 8:60] = 27
    mask = sitk.GetImageFromArray(bone)
    ct = sitk.GetImageFromArray(np.where(bone, 450, -50).astype(np.int16))
    planner = AutoScrewPlanner(ct, mask, config=PlannerConfig(mode="legacy"))
    analysis = _make_analysis(left_width=4.5)
    if comparison == "widths":
        analysis.legacy_pedicle_widths["left"] = 8.5

    entry = np.array([40.0, 54.0, 20.0])

    def planned(angle, facet_grade):
        radians = np.radians(angle)
        tip = entry - 30.0 * np.array([np.sin(radians), np.cos(radians), 0.0])
        grade = planner._grader.grade(entry, tip, 4.5, 27, side="left")
        assert (grade.grade, grade.breach_mm) == ("A", 0.0)
        return _alignment_screw(
            "L5", "left", angle, entry_lps=entry, target_lps=tip, length_mm=30.0,
            diameter_mm=4.5, metrics={"facet_grade": facet_grade},
        )

    straight = planned(0.0, 0)
    closer = planned(10.0, 1)

    def plan(_analysis, _side, window=None, *, sizing, body_centered, **_kwargs):
        if window is not None:
            return None, "no match"
        if comparison == "sweeps":
            return (closer if body_centered else straight), None
        if body_centered:
            return None, "no match"
        return (straight if sizing is analysis else closer), None

    monkeypatch.setattr(planner, "_plan_legacy_screw", plan)

    assert planner.plan_screw(analysis, "left") is closer


@pytest.mark.parametrize("mode", ["legacy", "optimizer"])
def test_s1_empty_target_window_sweeps_configured_nonnegative_angles(mode):
    from src.core.planner_config import PlannerConfig

    bone = np.zeros((45, 80, 80), dtype=np.uint8)
    bone[8:38, 10:66, 8:72] = 26
    mask = sitk.GetImageFromArray(bone)
    ct = sitk.GetImageFromArray(np.where(bone, 450, -50).astype(np.int16))
    angle = np.radians(75)
    analysis = _make_analysis(
        label=26, name="S1", left_center=np.array([46., 53., 20.]),
        left_axis=np.array([-np.sin(angle), np.cos(angle), 0.]),
        body_center=np.array([36., 36., 20.]),
    )
    config = PlannerConfig(
        mode=mode, max_convergence_deg=10.0, endplate_parallel=False,
        implant_diameters_mm=(4.0,), implant_lengths_mm=(30.0,),
    )

    screws = AutoScrewPlanner(ct, mask, config=config).plan_all([analysis], sides="left")

    assert len(screws) == 1
    assert 0.0 <= screws[0].convergence_angle <= 10.0 + 1e-9
    assert screws[0].gertzbein_grade == "A"
    assert not any(w.startswith("Optimizer found no feasible") for w in screws[0].warnings)


@pytest.mark.parametrize("mode", ["legacy", "optimizer"])
def test_narrow_opt_in_prefers_a_contained_s1_ray(mode):
    from src.core.auto_screw_planner import UNCONTAINED_NARROW_WARNING
    from src.core.planner_config import PlannerConfig

    z, y, x = np.ogrid[:45, :75, :75]
    corridor = ((y >= 11) & (y <= 63)
                & ((x - (46 + 0.12 * (y - 55)))**2 + (z - 20)**2 <= 4.0**2))
    mask = sitk.GetImageFromArray(np.where(corridor, 26, 0).astype(np.uint8))
    ct = sitk.GetImageFromArray(np.where(corridor, 450, -50).astype(np.int16))
    analysis = _make_analysis(
        label=26, name="S1", left_center=np.array([46., 55., 20.]),
        left_width=4.5, body_center=np.array([36., 36., 20.]),
    )
    config = PlannerConfig(mode=mode, endplate_parallel=False, implant_lengths_mm=(25.0,),
                           place_uncontained_narrow=True)

    screws = AutoScrewPlanner(ct, mask, config=config).plan_all([analysis], sides="left")

    assert len(screws) == 1
    screw = screws[0]
    relaxed = any(w.startswith("Convergence window relaxed") for w in screw.warnings)
    assert 0.0 <= screw.convergence_angle < 20.0 and relaxed
    assert screw.gertzbein_grade == "A"
    assert UNCONTAINED_NARROW_WARNING not in screw.warnings


@pytest.mark.parametrize("side, sign", [("left", 1), ("right", -1)])
def test_legacy_target_search_uses_requested_side_across_midline(side, sign):
    # Use a thoracic slab to isolate targeting. Its allowed angle range
    # includes the slight divergence from a head across the midline.
    bone = np.zeros((40, 60, 60), dtype=np.uint8)
    bone[8:32, 5:51, 8:52] = 32
    ct, mask = _make_image(np.where(bone, 500, -1000).astype(np.float32)), _make_image(bone)
    planner = AutoScrewPlanner(ct, mask)
    body = np.array([30.0, 20.0, 20.0])
    entry = np.array([30.0 - sign * 0.25, 47.0, 20.0])
    planner.TARGET_LATERAL_OFFSETS = (1.0,)

    target = planner._find_best_target(entry, np.array([0., 1., 0.]), body, 32, 4.0, side=side)

    assert target is not None
    assert sign * (target[0] - body[0]) > 0.0


@pytest.mark.parametrize("mode", ["legacy", "optimizer"])
@pytest.mark.parametrize("uncertain", [False, True])
def test_wide_corridor_can_fit_larger_screw_despite_low_width(mode, uncertain):
    from src.core.planner_config import PlannerConfig

    ct, mask = _make_bone_cylinder()
    analysis = _make_analysis(left_width=4.5)
    if uncertain:
        analysis.width_flags["left"] = "implausible"
    planner = AutoScrewPlanner(ct, mask, config=PlannerConfig(mode=mode))

    screws = planner.plan_all([analysis], sides="left")

    assert len(screws) == 1
    assert screws[0].diameter_mm > 4.0
    assert screws[0].gertzbein_grade == "A"
    assert screws[0].metrics["narrow_pedicle"] is True


def test_optimizer_retains_larger_valid_in_window_screw(monkeypatch):
    from src.core import auto_screw_planner
    from src.core.trajectory_optimizer import Candidate

    bone = np.zeros((40, 60, 60), dtype=np.uint8)
    bone[8:33, 5:43, 10:50] = 27
    ct, mask = _make_image(np.where(bone, 450, -50).astype(np.int16)), _make_image(bone)
    planner = AutoScrewPlanner(ct, mask)
    analysis = _make_analysis()
    entry = np.array([40.0, 42.0, 20.0])
    tip = np.array([31.0, 12.0, 20.0])
    angle = planner._compute_convergence_angle(entry, tip, "left")
    candidate = Candidate(entry, tip, np.linalg.norm(tip - entry), 6.0, 0, 1, 450,
                          angle, 0, 1, facet_grade=2)
    legacy = _alignment_screw("L5", "left", 20.0, diameter_mm=4.0,
                              metrics={"facet_grade": 2}, confidence=2.0)
    monkeypatch.setattr(auto_screw_planner, "optimize_screw", lambda *args, **kwargs: [candidate])
    monkeypatch.setattr(auto_screw_planner, "facet_violation_grade", lambda *_: (2, "facet"))
    compare = Mock(return_value=(legacy, None))
    monkeypatch.setattr(planner, "_plan_screw", compare)

    screws = planner.plan_all([analysis], sides="left")

    assert len(screws) == 1
    assert 15.0 <= screws[0].convergence_angle <= 35.0
    assert screws[0].gertzbein_grade == "A"
    assert screws[0].metrics["facet_grade"] == 2
    assert screws[0].diameter_mm == 6.0
    compare.assert_called_once_with(analysis, "left")


def test_legacy_narrow_failure_reports_missing_target_at_minimum_diameter(monkeypatch):
    ct, mask = _make_bone_cylinder()
    config = PlannerConfig(mode="legacy", implant_diameters_mm=(4.0, 6.0))
    planner = AutoScrewPlanner(ct, mask, config=config)
    analysis = _make_analysis(left_width=4.5)

    def entry_targets(entry, _axis, _center, _body, _label, _side, diameter, *_args):
        if diameter == 6.0:
            yield entry, np.array([35., 10., 20.]), 0.0

    monkeypatch.setattr(planner, "_legacy_entry_targets", entry_targets)
    monkeypatch.setattr(planner._grader, "grade", lambda *a, **kw: GradeResult(
        "B", 1.0, 0.0, 27, 450.0, 400.0,
    ))

    screw, reason = planner._plan_screw(analysis, "left")

    assert screw is None
    assert "no left target point" in reason
    assert "minimum catalogue diameter (4.0 mm)" in reason


@pytest.mark.parametrize("comparison", ["legacy", "prior_width", "construct"])
def test_plan_all_preserves_relaxed_l5_window_distance(monkeypatch, comparison):
    from src.core import auto_screw_planner
    from src.core.trajectory_optimizer import Candidate

    planner = AutoScrewPlanner(*_make_bone_cylinder())
    analysis = _make_analysis(left_width=4.5)
    if comparison == "prior_width":
        analysis.legacy_pedicle_widths["left"] = 8.5
    entry = np.array([40.0, 42.0, 20.0])

    def candidate(angle, diameter, score):
        radians = np.radians(angle)
        tip = entry - 30.0 * np.array([np.sin(radians), np.cos(radians), 0.0])
        return Candidate(entry, tip, 30.0, diameter, 0.0, 1.0, 450.0, angle, 0.0, score)

    straight = candidate(0.0, 6.0, 2.0)
    closer = candidate(2.5, 6.0 if comparison == "construct" else 5.5, 1.9)

    def optimize(_grader, sizing, *_args, **_kwargs):
        if comparison == "construct":
            return [closer, straight]
        return [straight if sizing is analysis else closer]

    def finalise(_analysis, side, pick, **_kwargs):
        return _alignment_screw(
            "L5", side, pick.convergence_deg, diameter_mm=pick.diameter,
            metrics={"facet_grade": 0},
        ), None

    monkeypatch.setattr(auto_screw_planner, "optimize_screw", optimize)
    monkeypatch.setattr(planner, "_screw_from_candidate", finalise)
    legacy = finalise(analysis, "left", closer)[0] if comparison == "legacy" else None
    monkeypatch.setattr(planner, "_plan_screw", lambda *_: (legacy, None))

    screw, = planner.plan_all([analysis], sides="left")

    assert screw.convergence_angle == pytest.approx(2.5)
    assert screw.diameter_mm == closer.diameter


@pytest.mark.parametrize("comparison", ["sweeps", "widths"])
def test_narrow_opt_in_merges_l5_facet_zero_and_one(monkeypatch, comparison):
    from src.core.auto_screw_planner import UNCONTAINED_NARROW_WARNING

    bone = np.zeros((45, 65, 70), dtype=np.uint8)
    bone[18:22, 8:55, 8:60] = 27
    bone[23, 48, 47] = 28
    mask = sitk.GetImageFromArray(bone)
    ct = sitk.GetImageFromArray(np.where(bone, 450, -50).astype(np.int16))
    analysis = _make_analysis(left_width=4.5)
    if comparison == "widths":
        analysis.legacy_pedicle_widths["left"] = 25.0
    config = PlannerConfig(
        mode="legacy", accepted_breach_grade="B", place_uncontained_narrow=True,
        implant_diameters_mm=(4.0,), implant_lengths_mm=(30.0,),
    )
    planner = AutoScrewPlanner(ct, mask, config=config)
    width_candidates = iter((False, True))

    def targets(_entry, _axis, _center, _body, _label, _side, _diameter,
                _normal, window, narrow, body_centered):
        if window is not None:
            return
        assert narrow
        if comparison == "widths" and body_centered:
            return
        closer = body_centered if comparison == "sweeps" else next(width_candidates)
        head = np.array([48.0 if closer else 39.0, 54.0, 20.0])
        angle = np.radians(10.0 if closer else 0.0)
        yield head, head - 30.0 * np.array([np.sin(angle), np.cos(angle), 0.0]), 0.0

    monkeypatch.setattr(planner, "_legacy_entry_targets", targets)
    screws = planner.plan_all([analysis], sides="left")

    assert len(screws) == 1
    screw = screws[0]
    assert (screw.gertzbein_grade, screw.breach_mm) == ("B", 1.0)
    assert screw.metrics["medial_breach_mm"] == screw.metrics["lateral_breach_mm"] == 0.0
    assert UNCONTAINED_NARROW_WARNING in screw.warnings
    assert screw.convergence_angle == pytest.approx(10.0)
    assert screw.metrics["facet_grade"] == 1


@pytest.mark.parametrize("mode", ["legacy", "optimizer"])
def test_l5_opt_in_avoids_facet_fallback(mode, monkeypatch):
    from src.core import auto_screw_planner
    from src.core.auto_screw_planner import UNCONTAINED_NARROW_WARNING
    from src.core.trajectory_optimizer import Candidate

    bone = np.zeros((45, 65, 70), dtype=np.uint8)
    bone[18:22, 8:55, 15:60] = 27
    bone[15:26, 8:55, 15:36] = 27
    bone[22, 53:55, 15:36] = 28
    mask = sitk.GetImageFromArray(bone)
    ct = sitk.GetImageFromArray(np.where(bone, 450, -50).astype(np.int16))
    analysis = _make_analysis(
        left_center=np.array([35., 40., 20.]), left_axis=np.array([0., 1., 0.]),
        left_width=4.5, body_center=np.array([32., 20., 20.]),
    )
    config = PlannerConfig(
        mode=mode, endplate_parallel=False, accepted_breach_grade="B",
        place_uncontained_narrow=True,
        implant_diameters_mm=(4.0,), implant_lengths_mm=(30.0,),
    )

    planner = AutoScrewPlanner(ct, mask, config=config)
    if mode == "optimizer":
        # The real optimizer can find a contained facet-safe trajectory on
        # this phantom. Supply the measured facet fallback to exercise the
        # cross-backend comparison, with real final grading and legacy search.
        fallback_config = PlannerConfig(
            mode="legacy", endplate_parallel=False, accepted_breach_grade="B",
            implant_diameters_mm=(4.0,), implant_lengths_mm=(30.0,),
        )
        fallback, = AutoScrewPlanner(ct, mask, config=fallback_config).plan_all(
            [analysis], sides="left"
        )
        assert fallback.metrics["facet_grade"] >= 2
        candidate = Candidate(
            fallback.entry_lps, fallback.target_lps, fallback.length_mm,
            fallback.diameter_mm, 0.0, 1.0, 450.0, fallback.convergence_angle,
            0.0, 1.0, facet_grade=int(fallback.metrics["facet_grade"]),
        )
        monkeypatch.setattr(auto_screw_planner, "optimize_screw", lambda *a, **k: [candidate])

    screw, = planner.plan_all([analysis], sides="left")

    assert screw.metrics["facet_grade"] <= 1
    assert (screw.gertzbein_grade, screw.breach_mm) == ("B", 1.0)
    assert screw.metrics["medial_breach_mm"] == screw.metrics["lateral_breach_mm"] == 0.0
    assert screw.convergence_angle >= 0.0
    assert UNCONTAINED_NARROW_WARNING in screw.warnings


@pytest.mark.parametrize("mode", ["legacy", "optimizer"])
def test_l5_retries_earlier_coronal_geometry_after_primary_failure(mode):
    ct, mask = _make_bone_cylinder()
    earlier = _make_analysis()
    analysis = _make_analysis(left_center=np.array([100., 37., 20.]))
    analysis.earlier_l5_coronal = earlier
    config = PlannerConfig(mode=mode)
    planner = AutoScrewPlanner(ct, mask, config=config)

    expected, = planner.plan_all([earlier], sides="left")
    recovered, = planner.plan_all([analysis], sides="left")

    np.testing.assert_array_equal(recovered.entry_lps, expected.entry_lps)
    np.testing.assert_array_equal(recovered.target_lps, expected.target_lps)
    assert recovered.gertzbein_grade == "A"
    assert recovered.metrics["medial_breach_mm"] == 0.0
    assert not planner.skipped_sides
    assert any("Earlier L5 coronal geometry" in note for note in recovered.warnings)


@pytest.mark.parametrize("mode", ["legacy", "optimizer"])
@pytest.mark.parametrize("label", [27, 28, 32], ids=["L5", "L4", "T12"])
def test_thin_coronal_pedicles_plan_both_sides(label, mode):
    from src.core.pedicle_analyzer import PedicleAnalyzer

    bone = np.zeros((50, 70, 80), dtype=np.uint8)
    bone[12:39, 8:37, 18:62] = label
    bone[23:28, 34:55, 24:34] = label
    bone[23:28, 34:55, 46:56] = label
    mask = _make_image(bone)
    ct = _make_image(np.where(bone, 450, -50).astype(np.int16))
    analysis, = PedicleAnalyzer(mask).analyze_all([label])
    assert analysis.success
    assert analysis.left_pedicle_height == analysis.right_pedicle_height == 5.0
    planner = AutoScrewPlanner(ct, mask, config=PlannerConfig(mode=mode))

    screws = planner.plan_all([analysis])

    assert {screw.side for screw in screws} == {"left", "right"}
    assert all(screw.gertzbein_grade == "A" and screw.diameter_mm == 4.0 for screw in screws)
    assert not planner.skipped_sides


@pytest.mark.parametrize("mode", ["legacy", "optimizer"])
def test_s1_uses_shorter_length_when_preferred_tip_crosses_midline(mode, monkeypatch):
    from src.core import trajectory_optimizer

    bone = np.zeros((40, 65, 70), dtype=np.uint8)
    bone[8:32, 8:55, 12:52] = 26
    mask = _make_image(bone)
    ct = _make_image(np.where(bone, 450, -50).astype(np.int16))
    analysis = _make_analysis(label=26, name="S1")
    planner = AutoScrewPlanner(ct, mask, config=PlannerConfig(
        mode=mode, endplate_parallel=False, implant_diameters_mm=(4.0,),
        implant_lengths_mm=(20.0, 30.0),
    ))
    head = np.array([22., 53., 20.])
    angle = np.radians(20.0)
    direction = np.array([np.sin(angle), -np.cos(angle), 0.])
    shorter = head + 20.0 * direction
    longer = head + 30.0 * direction
    assert shorter[0] < analysis.vertebral_body_center[0] < longer[0]

    if mode == "legacy":
        # The initial target is ipsilateral. Real seating extends this ray.
        monkeypatch.setattr(planner, "_legacy_entry_targets", lambda *a: iter([(head, shorter, 0.)]))
    else:
        monkeypatch.setattr(
            trajectory_optimizer, "generate_candidates",
            lambda *a, **k: (np.array([head, head]), np.array([longer, shorter]), np.array([30., 20.])),
        )
        monkeypatch.setattr(planner, "_legacy_fallback", Mock(side_effect=AssertionError))

    screw, = planner.plan_all([analysis], sides="right")

    assert screw.gertzbein_grade == "A"
    assert screw.length_mm == pytest.approx(20.0)
    assert screw.entry_lps[0] < analysis.vertebral_body_center[0]
    assert screw.target_lps[0] < analysis.vertebral_body_center[0]
    assert not planner.skipped_sides


@pytest.mark.parametrize("mode", ["legacy", "optimizer"])
def test_midline_entry_skips_side_when_search_has_no_alternative(mode, monkeypatch):
    from src.core import trajectory_optimizer

    bone = np.zeros((40, 65, 70), dtype=np.uint8)
    bone[8:32, 8:55, 12:52] = 28
    mask = _make_image(bone)
    ct = _make_image(np.where(bone, 450, -50).astype(np.int16))
    analysis = _make_analysis(label=28, name="L4")
    planner = AutoScrewPlanner(ct, mask, config=PlannerConfig(
        mode=mode, endplate_parallel=False, implant_diameters_mm=(4.0,),
        implant_lengths_mm=(30.0,),
    ))
    head = np.array([analysis.vertebral_body_center[0], 53., 20.])
    tip = head - np.array([0., 30., 0.])
    targets = [(head, tip, 0.)] if mode == "legacy" else []
    monkeypatch.setattr(planner, "_legacy_entry_targets", lambda *a: iter(targets))
    monkeypatch.setattr(
        trajectory_optimizer, "generate_candidates",
        lambda *a, **k: (head[None, :], tip[None, :], np.array([30.])),
    )

    assert planner.plan_all([analysis], sides="left") == []
    assert planner.skipped_sides == [("L4", "left", trajectory_optimizer.NO_IPSILATERAL_TRAJECTORY)]


@pytest.mark.parametrize("mode", ["legacy", "optimizer"])
def test_thin_corridor_preserves_contained_diameter_skip_reason(mode):
    bone = np.zeros((44, 60, 70), dtype=np.uint8)
    bone[10:34, 6:34, 15:55] = 28
    bone[20:24, 34:46, 48:52] = 28
    mask = _make_image(bone)
    ct = _make_image(np.where(bone, 450, -50).astype(np.int16))
    analysis = _make_analysis(
        label=28, name="L4", left_center=np.array([50., 40., 22.]),
        left_width=10.0, body_center=np.array([35., 20., 22.]),
    )
    planner = AutoScrewPlanner(ct, mask, config=PlannerConfig(mode=mode))

    assert planner.plan_all([analysis], sides="left") == []
    assert planner.skipped_sides == [("L4", "left", "no contained left screw diameter in the catalogue")]


@pytest.mark.parametrize("mode", ["legacy", "optimizer"])
def test_crossing_ray_with_body_breach_preserves_skip_reason(mode, monkeypatch):
    from src.core import trajectory_optimizer
    from src.core.screw_grading import ENTRY_ZONE_MM

    bone = np.zeros((40, 65, 70), dtype=np.uint8)
    bone[8:32, 8:55, 12:52] = 28
    bone[:, 35:40, :] = 0
    mask = _make_image(bone)
    ct = _make_image(np.where(bone, 450, -50).astype(np.int16))
    analysis = _make_analysis(label=28, name="L4", left_width=4.5)
    head = np.array([36., 53., 20.])
    angle = np.radians(20.0)
    tip = head + 30.0 * np.array([-np.sin(angle), -np.cos(angle), 0.])
    config = PlannerConfig(
        mode=mode, endplate_parallel=False, implant_diameters_mm=(4.0,),
        implant_lengths_mm=(30.0,),
    )
    planner = AutoScrewPlanner(ct, mask, config=config)
    assert head[0] > analysis.vertebral_body_center[0] > tip[0]
    for point in (head, tip):
        assert mask[mask.TransformPhysicalPointToIndex(point)] == 28
    grade = planner._grader.grade(head, tip, 4.0, 28, side="left", entry_zone_mm=ENTRY_ZONE_MM)
    assert grade.breach_mm == pytest.approx(3.0)

    if mode == "legacy":
        monkeypatch.setattr(planner, "_legacy_entry_targets", lambda *a: iter([(head, tip, 0.)]))
        monkeypatch.setattr(planner, "_seat_head_and_extend", lambda *a: (head, tip))
        monkeypatch.setattr(planner, "_seating_options", lambda *a: iter(()))
        reason = "no contained left screw diameter in the catalogue"
    else:
        monkeypatch.setattr(planner, "_legacy_entry_targets", lambda *a: iter(()))
        monkeypatch.setattr(
            trajectory_optimizer, "generate_candidates",
            lambda *a, **k: (head[None, :], tip[None, :], np.array([30.])),
        )
        reason = "no left target point in the vertebral body"

    assert planner.plan_all([analysis], sides="left") == []
    assert planner.skipped_sides == [("L4", "left", reason)]


@pytest.mark.parametrize("single_grade_passes", [False, True])
def test_optimizer_checks_single_grade_before_report_of_crossing(monkeypatch, single_grade_passes):
    from src.core import trajectory_optimizer

    bone = np.zeros((40, 65, 70), dtype=np.uint8)
    bone[8:32, 8:55, 12:52] = 28
    mask = _make_image(bone)
    ct = _make_image(np.where(bone, 450, -50).astype(np.int16))
    analysis = _make_analysis(label=28, name="L4")
    config = PlannerConfig(
        mode="optimizer", endplate_parallel=False, implant_diameters_mm=(4.0,),
        implant_lengths_mm=(30.0,),
    )
    planner = AutoScrewPlanner(ct, mask, config=config)
    head = np.array([analysis.vertebral_body_center[0], 53., 20.])
    tip = head - np.array([0., 30., 0.])
    monkeypatch.setattr(
        trajectory_optimizer, "generate_candidates",
        lambda *a, **k: (head[None, :], tip[None, :], np.array([30.])),
    )
    if not single_grade_passes:
        monkeypatch.setattr(
            planner._grader, "grade",
            Mock(return_value=GradeResult("C", 3.0, 0.0, 28, 450.0, 450.0)),
        )
    rejections = set()

    assert trajectory_optimizer.optimize_screw(
        planner._grader, analysis, "left", config, rejections=rejections,
    ) == []
    assert (trajectory_optimizer.NO_IPSILATERAL_TRAJECTORY in rejections) == single_grade_passes

    reason = "no contained left screw diameter in the catalogue"
    monkeypatch.setattr(planner, "_legacy_fallback", Mock(return_value=(None, reason)))
    assert planner.plan_all([analysis], sides="left") == []
    assert planner.skipped_sides == [("L4", "left", reason)]


@pytest.mark.parametrize("facet,breach,diameter,angle,left_x,aligned", [
    (0, 0.0, 6.0, 25.0, 52.0, True),
    (1, 0.0, 6.0, 25.0, 52.0, False),
    (2, 0.0, 6.0, 25.0, 52.0, False),
    (0, 1.0, 6.0, 25.0, 52.0, False),
    (0, 0.0, 5.0, 25.0, 52.0, False),
    (0, 0.0, 6.0, 15.0, 52.0, False),
    (0, 0.0, 5.0, 25.0, 50.0, False),
])
def test_optimizer_aligns_s1_to_final_same_side_l5(
    monkeypatch, facet, breach, diameter, angle, left_x, aligned,
):
    from tests.test_trajectory_optimizer import _construct_candidate

    ct, mask = _make_bone_cylinder()
    planner = AutoScrewPlanner(ct, mask)
    s1 = _make_analysis(label=26, name="S1")
    l5 = _make_analysis()
    original = _construct_candidate([left_x, 45.0, 0.0], 25.0, 1.0)
    alternative = _construct_candidate([42.0, 65.0, 0.0], angle, 0.95)
    alternative.facet_grade = facet
    alternative.breach_mm = breach
    alternative.diameter = diameter
    l5_candidate = _construct_candidate([50.0, 45.0, 30.0], 20.0, 1.0)

    def candidates(analysis, side, *_):
        pool = [original, alternative] if analysis is s1 else [l5_candidate]
        return pool, analysis

    def as_screw(analysis, side, candidate, sizing=None):
        name = analysis.vertebra.name
        entry = candidate.entry
        if name == "L5":
            # The finalized L5 can differ from the chosen candidate after rechecks.
            entry = np.array([40.0, 40.0, 30.0]) if side == "left" else candidate.entry
        return _alignment_screw(
            name, side, candidate.convergence_deg, entry_lps=entry,
            gertzbein_grade="B" if candidate.breach_mm else "A",
            diameter_mm=candidate.diameter, breach_mm=candidate.breach_mm,
            metrics={"facet_grade": candidate.facet_grade},
        ), None

    monkeypatch.setattr(planner, "_optimize_side", candidates)
    monkeypatch.setattr(planner, "_finish_optimized_side", as_screw)
    monkeypatch.setattr(planner, "_screw_from_candidate", as_screw)

    results = planner.plan_all([s1, l5])

    assert not planner.skipped_sides
    assert len(results) == 4
    left = next(s for s in results if (s.vertebra_name, s.side) == ("S1", "left"))
    right = next(s for s in results if (s.vertebra_name, s.side) == ("S1", "right"))
    np.testing.assert_array_equal(left.entry_lps, alternative.entry if aligned else original.entry)
    np.testing.assert_array_equal(right.entry_lps, original.entry)
    prefix = "Rod line to L5 deviates laterally by "
    warnings = [w for w in left.warnings if w.startswith(prefix)]
    assert bool(warnings) == (not aligned and left_x > 50.0)
    if warnings:
        assert len(warnings) == 1
        assert float(warnings[0].removeprefix(prefix).removesuffix(" mm")) == 12.0
    assert not any(w.startswith("Rod line to L5") for w in right.warnings)


def test_s1_rod_search_reaches_l5_x_outside_the_pedicle_grid(monkeypatch):
    from src.core.pedicle_analyzer import PedicleAnalyzer

    _, s1 = _make_bone_cylinder(label=26)
    _, l5 = _make_bone_cylinder(label=27)
    s1_arr = sitk.GetArrayFromImage(s1)
    # Connect the wider S1 posterior entry to the body so a safe screw can use it.
    s1_arr[10:30, 19:45, 35:56] = 26
    bone = np.concatenate((s1_arr, sitk.GetArrayFromImage(l5)))
    mask = sitk.GetImageFromArray(bone)
    ct = sitk.GetImageFromArray(np.where(bone, 450, -50).astype(np.int16))
    s1_analysis = _make_analysis(label=26, name="S1", left_width=6.5)
    s1_analysis.vertebra = next(v for v in PedicleAnalyzer(mask).get_available_vertebrae() if v.label == 26)
    l5_analysis = _make_analysis(
        left_center=np.array([40.0, 37.0, 60.0]),
        body_center=np.array([30.0, 18.0, 60.0]),
    )
    planner = AutoScrewPlanner(ct, mask, config=PlannerConfig(endplate_parallel=False))

    # Place L5 farther lateral than the S1 grid, but inside the broad S1 corridor.
    original = next(s for s in planner.plan_all([s1_analysis], sides="left") if s.vertebra_name == "S1")
    l5_entry = np.array([52.0, 44.0, 60.0])
    original_finish = planner._finish_optimized_side

    def finish(analysis, side, candidate, sizing):
        if analysis is l5_analysis:
            return _alignment_screw("L5", "left", 20.0, entry_lps=l5_entry), None
        return original_finish(analysis, side, candidate, sizing)

    monkeypatch.setattr(planner, "_finish_optimized_side", finish)
    chosen = next(s for s in planner.plan_all([s1_analysis, l5_analysis], sides="left")
                  if s.vertebra_name == "S1")

    assert abs(chosen.entry_lps[0] - l5_entry[0]) < 1.0
    assert abs(original.entry_lps[0] - l5_entry[0]) > 6.0
    assert chosen.diameter_mm == original.diameter_mm
    assert chosen.gertzbein_grade == original.gertzbein_grade == "A"
    assert chosen.metrics["facet_grade"] == original.metrics["facet_grade"] == 0
    assert 20.0 <= chosen.convergence_angle <= 35.0
    assert chosen.target_lps[0] > s1_analysis.vertebral_body_center[0]


@pytest.mark.parametrize("offset,improvement,length,outside_band,replace_screw", [
    (3.0, 3.0, 50.0, False, False),
    (12.0, 1.99, 50.0, False, False),
    (12.0, 2.0, 50.0, False, True),
    (12.0, 12.0, 45.0, False, False),
    (12.0, 12.0, 50.0, True, False),
    (22.4, 22.4, 50.0, False, True),
])
def test_s1_alignment_preserves_length_and_endplate_band(
    monkeypatch, offset, improvement, length, outside_band, replace_screw,
):
    from src.core import auto_screw_planner
    from src.core.auto_screw_planner import LEGACY_WIDTH_RECHECK_WARNING
    from src.core.trajectory_optimizer import endplate_band_relaxed_warning
    from tests.test_trajectory_optimizer import _construct_candidate

    ct, mask = _make_bone_cylinder()
    planner = AutoScrewPlanner(ct, mask)
    s1 = _make_analysis(label=26, name="S1")
    sizing_warnings = [
        "Diameter reduced from 6.5 to 6.0 mm after trajectory checks",
        LEGACY_WIDTH_RECHECK_WARNING,
    ]
    screw = _alignment_screw(
        "S1", "left", 25.0, entry_lps=np.array([40.0 + offset, 40.0, 0.0]),
        metrics={"facet_grade": 0, "endplate_angle_deg": 0.0},
        length_mm=25.0 if offset == 22.4 else 50.0, warnings=sizing_warnings.copy(),
    )
    l5 = _alignment_screw("L5", "left", 20.0, entry_lps=np.array([40.0, 40.0, 30.0]))
    candidate = _construct_candidate([40.0 + offset - improvement, 40.0, 0.0], 25.0, 1.0)
    candidate.length = length
    if outside_band:
        candidate.endplate_deviation_deg = 15.0
        candidate.warnings.append(endplate_band_relaxed_warning(planner.config.endplate_tolerance_deg))
    aligned = _alignment_screw(
        "S1", "left", 25.0, entry_lps=candidate.entry, length_mm=length,
        metrics={"facet_grade": 0, "endplate_angle_deg": candidate.endplate_deviation_deg},
        warnings=candidate.warnings.copy(),
    )
    monkeypatch.setattr(auto_screw_planner, "s1_rod_entry_seeds", Mock(return_value=np.empty((0, 3))))
    monkeypatch.setattr(planner, "_screw_from_candidate", Mock(return_value=(aligned, None)))
    search = Mock(side_effect=lambda screw, x: planner._aligned_s1_candidate(screw, x, (s1, s1, [candidate])))
    results = [l5, screw]

    planner._align_s1_entries(results, search)

    assert search.call_count == int(offset > 3.0)
    assert results[1] is (aligned if replace_screw else screw)
    assert all(results[1].warnings.count(warning) == 1 for warning in sizing_warnings)


def test_s1_alignment_search_failure_keeps_planned_screws_and_checks_both_sides(caplog):
    ct, mask = _make_bone_cylinder()
    planner = AutoScrewPlanner(ct, mask)
    screws = [
        _alignment_screw("L5", "left", 20.0),
        _alignment_screw("L5", "right", 20.0),
        _alignment_screw("S1", "left", 25.0, entry_lps=np.array([32.0, 40.0, 0.0])),
        _alignment_screw("S1", "right", 25.0, entry_lps=np.array([8.0, 40.0, 0.0])),
    ]
    results = screws.copy()
    search = Mock(side_effect=[RuntimeError("synthetic search failure"), None])

    planner._align_s1_entries(results, search)

    assert search.call_count == 2
    assert all(actual is expected for actual, expected in zip(results, screws, strict=True))
    assert all(screw.warnings == ["Rod line to L5 deviates laterally by 12.0 mm"]
               for screw in results[2:])
    assert "S1 rod alignment search failed" in caplog.text


def test_legacy_s1_alignment_uses_width_recheck_sizing(monkeypatch):
    from src.core import auto_screw_planner
    from src.core.auto_screw_planner import LEGACY_WIDTH_RECHECK_WARNING

    ct, mask = _make_bone_cylinder()
    planner = AutoScrewPlanner(ct, mask, config=PlannerConfig(mode="legacy"))
    s1 = _make_analysis(label=26, name="S1", left_width=7.0)
    s1.legacy_pedicle_widths = {"left": 4.0}
    l5 = _make_analysis()
    original = _alignment_screw(
        "S1", "left", 25.0, entry_lps=np.array([52.0, 40.0, 0.0]),
        warnings=[LEGACY_WIDTH_RECHECK_WARNING], metrics={"facet_grade": 0},
    )
    l5_screw = _alignment_screw("L5", "left", 20.0, entry_lps=np.array([40.0, 40.0, 30.0]))
    monkeypatch.setattr(
        planner, "_plan_screw_with_earlier_l5",
        lambda analysis, side: (original if analysis is s1 else l5_screw, None),
    )
    monkeypatch.setattr(auto_screw_planner, "s1_rod_entry_seeds", Mock(return_value=np.array([[40., 40., 0.]])))
    optimize = Mock(return_value=[])
    monkeypatch.setattr(auto_screw_planner, "optimize_screw", optimize)

    assert planner.plan_all([s1, l5], sides="left")[0] is original
    args, kwargs = optimize.call_args
    assert args[1].left_pedicle_width == 4.0
    assert kwargs["narrow"]


@pytest.mark.parametrize("include_preferred_angle", [False, True])
def test_s1_rod_search_keeps_equal_relaxed_angle_candidates(monkeypatch, include_preferred_angle):
    from src.core import auto_screw_planner, trajectory_optimizer

    bone = np.zeros((40, 80, 80), dtype=np.uint8)
    bone[8:32, 8:66, 8:72] = 26
    mask = _make_image(bone)
    ct = _make_image(np.where(bone, 450, -50).astype(np.int16))
    s1 = _make_analysis(label=26, name="S1", left_width=7.0)
    config = PlannerConfig(endplate_parallel=False, implant_lengths_mm=(40.0,))
    planner = AutoScrewPlanner(ct, mask, config=config)
    original = _alignment_screw(
        "S1", "left", 15.0, entry_lps=np.array([67.0, 63.0, 20.0]), metrics={"facet_grade": 0},
    )
    head = np.array([55.0, 63.0, 20.0])
    angles = np.radians([15.0, 25.0] if include_preferred_angle else [15.0])
    tips = head - 40.0 * np.column_stack((np.sin(angles), np.cos(angles), np.zeros(len(angles))))
    monkeypatch.setattr(auto_screw_planner, "s1_rod_entry_seeds", Mock(return_value=head[None, :]))
    monkeypatch.setattr(
        trajectory_optimizer, "generate_candidates",
        Mock(return_value=(np.tile(head, (len(angles), 1)), tips, np.full(len(angles), 40.0))),
    )

    aligned = planner._aligned_s1_candidate(original, head[0], (s1, s1, []))

    assert aligned is not None
    assert aligned.convergence_angle == pytest.approx(15.0)
    np.testing.assert_array_equal(aligned.entry_lps, head)
    assert any(w.startswith("Convergence window relaxed") for w in aligned.warnings)


@pytest.mark.parametrize("include_in_band,endplate_parallel,expected_offset,expected_angle,expected_warnings", [
    (True, True, 2.0, 0.0, []),
    (False, True, 0.0, 15.0, ["Endplate band relaxed: deviation 15° exceeds the ±10° tolerance"]),
    (True, False, 0.0, 15.0, []),
])
def test_s1_rod_search_prefers_endplate_band(
    monkeypatch, include_in_band, endplate_parallel, expected_offset, expected_angle, expected_warnings,
):
    from src.core import auto_screw_planner, trajectory_optimizer

    bone = np.zeros((40, 80, 80), dtype=np.uint8)
    bone[8:32, 8:66, 8:72] = 26
    mask = _make_image(bone)
    ct = _make_image(np.where(bone, 450, -50).astype(np.int16))
    s1 = _make_analysis(
        label=26, name="S1", left_width=7.0, upper_endplate_normal=np.array([0.0, 0.0, 1.0]),
    )
    config = PlannerConfig(
        endplate_parallel=endplate_parallel, endplate_tolerance_deg=10.0, implant_lengths_mm=(40.0,),
    )
    planner = AutoScrewPlanner(ct, mask, config=config)
    entry_x = 55.0
    original = _alignment_screw(
        "S1", "left", 25.0, entry_lps=np.array([67.0, 63.0, 20.0]),
        metrics={"facet_grade": 0, "endplate_angle_deg": 15.0},
    )
    heads = np.array([[entry_x, 63.0, 16.0], [entry_x + 2.0, 63.0, 16.0]])
    if not include_in_band:
        heads = heads[:1]
    pitch = np.radians([15.0, 0.0][:len(heads)])
    convergence = np.radians(25.0)
    tips = heads + 40.0 * np.column_stack((
        -np.sin(convergence) * np.cos(pitch), -np.cos(convergence) * np.cos(pitch), np.sin(pitch),
    ))
    monkeypatch.setattr(auto_screw_planner, "s1_rod_entry_seeds", Mock(return_value=heads[:1]))
    monkeypatch.setattr(
        trajectory_optimizer, "generate_candidates",
        Mock(return_value=(heads, tips, np.full(len(heads), 40.0))),
    )

    aligned = planner._aligned_s1_candidate(original, entry_x, (s1, s1, []))

    assert aligned is not None
    assert abs(aligned.entry_lps[0] - entry_x) == pytest.approx(expected_offset)
    assert aligned.metrics["endplate_angle_deg"] == pytest.approx(expected_angle)
    assert [w for w in aligned.warnings if w.startswith("Endplate band relaxed")] == expected_warnings
