"""Tests for the candidate-based multi-objective trajectory optimiser."""

import logging
import math
import os
import sys
import time

import numpy as np
import pytest
import SimpleITK as sitk

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from src.core.pedicle_analyzer import PedicleAnalyzer
from src.core.planner_config import PlannerConfig
from src.core.screw_geometry import (
    craniocaudal_angle_deg,
    endplate_angle_deg,
    endplate_slope_deg,
)
from src.core.screw_grading import ENTRY_ZONE_MM, BatchResult, ScrewGrader
from src.core.trajectory_optimizer import (
    DEFAULT_WEIGHTS,
    ENDPLATE_BAND_RELAXED_PREFIX,
    MAX_CONVERGENCE_RECENTRE_DEG,
    SAFETY_CAP_MM,
    TIP_MARGIN_RELIEF_MM,
    TIP_SEGMENT_MM,
    OptimizerWeights,
    _seat_entries,
    _trajectory_angles,
    anterior_margin_clear,
    dorsal_approach_clear,
    endplate_band_relaxed_warning,
    generate_candidates,
    make_planner,
    optimize_screw,
    score_candidates,
    seat_on_cortex,
)
from tests.test_pedicle_analyzer import (
    _make_anatomical_phantom,
    _make_tilted_endplate_phantom,
)

LABEL = 28


def _setup(hu_gradient=False, with_arch=False):
    """Phantom + matching CT + pedicle analysis.

    The optimiser tests default to ``with_arch=False``: the phantom's laminar
    arch only touches the pedicles at their x axis and is separated from them by
    air elsewhere, so the posterior ray-cast entry lands inside the lamina with
    no drillable bone behind it -- an artefact of the phantom, which the
    reachability check correctly rejects (see
    ``test_buried_entry_on_arch_phantom_is_rejected``).
    """
    mask = _make_anatomical_phantom(with_arch=with_arch)
    arr = sitk.GetArrayFromImage(mask)
    hu = np.where(arr > 0, 300, -50).astype(np.int16)
    if hu_gradient:   # denser bone on the cranial half of the body
        hu[32:, :, :] = np.where(arr[32:, :, :] > 0, 600, -50)
    ct = sitk.GetImageFromArray(hu)
    ct.CopyInformation(mask)
    analyzer = PedicleAnalyzer(mask)
    analysis = analyzer.analyze_pedicle(analyzer.get_available_vertebrae()[0])
    return ct, mask, analysis


def test_candidates_are_generated_for_both_sides():
    ct, mask, analysis = _setup()
    grader = ScrewGrader(mask, ct)
    entries, targets, lengths = generate_candidates(grader, analysis, "left", PlannerConfig())
    assert entries.shape[0] > 100 and entries.shape == targets.shape
    assert set(np.unique(lengths)) <= set(PlannerConfig().implant_lengths_mm)


def test_best_candidate_is_feasible_and_through_pedicle():
    ct, mask, analysis = _setup()
    best = optimize_screw(ScrewGrader(mask, ct), analysis, "left", PlannerConfig())[0]
    assert best.breach_mm == 0.0 and best.min_wall_mm >= 1.0
    d = best.target - best.entry
    hits = sum(1 for t in np.linspace(0, 1, 40) if 48 <= (best.entry + d * t)[1] < 62 and abs((best.entry + d * t)[0] - 60) <= 4)
    assert hits >= 8


def test_density_weight_prefers_denser_bone():
    ct, mask, analysis = _setup(hu_gradient=True)
    grader = ScrewGrader(mask, ct)
    low = optimize_screw(grader, analysis, "left", PlannerConfig(), OptimizerWeights(density=0.0))[0]
    high = optimize_screw(grader, analysis, "left", PlannerConfig(), OptimizerWeights(density=3.0))[0]
    assert high.mean_hu >= low.mean_hu


def test_scores_have_named_components():
    ct, mask, analysis = _setup()
    best = optimize_screw(ScrewGrader(mask, ct), analysis, "left", PlannerConfig())[0]
    assert {"safety", "density", "length", "endplate", "centering"} <= set(best.components)


def test_rod_misalignment_zero_for_collinear_heads():
    from src.core.trajectory_optimizer import rod_misalignment_mm
    heads = np.array([[0, 0, 0], [0, 0, 30], [0, 0, 60]], float)
    assert rod_misalignment_mm(heads) == pytest.approx(0.0)
    assert rod_misalignment_mm(np.array([[0, 0, 0], [0, 5, 30], [0, 0, 60]], float)) > 1.0


def test_construct_prefers_aligned_heads_within_score_tolerance():
    from src.core.trajectory_optimizer import Candidate, OptimizerWeights, optimize_construct
    def cand(entry, score):
        return Candidate(entry=np.array(entry, float), target=np.array(entry, float) + [0, -40, 0], length=40, diameter=6,
                         breach_mm=0, min_wall_mm=2, mean_hu=300, convergence_deg=10, craniocaudal_deg=0, score=score, components={})
    per = {("L3", "left"): [cand([20, 30, 60], 1.00), cand([20, 30, 60], 0.99)],
           ("L4", "left"): [cand([26, 30, 30], 1.00), cand([20, 30, 30], 0.95)],   # misaligned best, aligned runner-up
           ("L5", "left"): [cand([20, 30, 0], 1.00)]}
    chosen = optimize_construct(per, OptimizerWeights(rod=1.0))
    assert chosen[("L4", "left")].entry[0] == pytest.approx(20.0)


# ---------------------------------------------------------------- reachability
def test_seated_entry_lies_on_corridor_surface():
    """The seated entry is the *last* point on the ray whose cross-section fits."""
    ct, mask, analysis = _setup()
    grader = ScrewGrader(mask, ct)
    center = np.asarray(analysis.left_pedicle_center, dtype=np.float64)
    direction = np.array([[0.0, -1.0, 0.0]])            # straight anterior
    radius = 3.0
    entries, travel = _seat_entries(
        grader, center[None, :], direction, np.array([20.0]), LABEL, radius
    )
    entry = entries[0]
    assert travel[0] == pytest.approx(float(np.linalg.norm(entry - center)))
    probe = np.array([entry, entry - direction[0] * 0.5])   # here, and 0.5 mm further back
    d_out, d_in = grader.distances_at_points(probe, LABEL)
    assert d_out[0] == 0.0 and d_in[0] >= radius            # the screw fits at the entry
    assert d_out[1] > 0.0 or d_in[1] < radius               # ...and not one step behind it


def test_buried_entry_on_arch_phantom_is_rejected():
    """Reject buried entries while allowing reachable smaller trajectories.

    The arch touches the pedicle only along a line, with air beneath it
    elsewhere.  Heads are now seated on the first surface each trajectory meets
    on the way out, which under the arch is the pedicle's own surface facing
    that pocket -- a drill would have to go through the lamina and cross the
    pocket to get there.  :func:`dorsal_approach_clear` discards those heads;
    this used to be caught only by proxy, through the burial bound.
    """
    ct, mask, analysis = _setup(with_arch=True)
    analysis.left_pedicle_width = 9.0  # Explicit diameter fixture for this test.
    grader = ScrewGrader(mask, ct)
    diagnostics = {}
    generate_candidates(grader, analysis, "left", PlannerConfig(), diagnostics=diagnostics)

    assert diagnostics["occluded_entries"] > 0
    ranked = optimize_screw(grader, analysis, "left", PlannerConfig())
    assert ranked and ranked[0].diameter == pytest.approx(5.0)
    for candidate in ranked:
        direction = (candidate.target - candidate.entry) / candidate.length
        assert dorsal_approach_clear(grader, candidate.entry[None, :], direction[None, :], LABEL)[0]
        grade = grader.grade(
            candidate.entry, candidate.target, candidate.diameter, LABEL,
            side="left", entry_zone_mm=ENTRY_ZONE_MM,
        )
        assert grade is not None and grade.grade == "A"


def test_best_candidate_reaches_the_posterior_cortex():
    """The head sits on the dorsal cortex of its own trajectory: nothing to climb."""
    ct, mask, analysis = _setup()
    grader = ScrewGrader(mask, ct)
    best = optimize_screw(grader, analysis, "left", PlannerConfig())[0]
    direction = (best.target - best.entry) / np.linalg.norm(best.target - best.entry)
    _, climb = seat_on_cortex(grader, best.entry[None, :], direction[None, :], LABEL)
    assert climb[0] == 0.0


# --------------------------------------------------------------- runtime bound
def test_optimizer_bounds_runtime_and_exhausts_catalogue(monkeypatch):
    """The impossible anterior margin rejects every diameter before batch grading."""
    from src.core import trajectory_optimizer

    ct, mask, analysis = _setup()
    analysis.left_pedicle_width = 9.0
    grader = ScrewGrader(mask, ct)
    tried = []
    generated = trajectory_optimizer.generate_candidates

    def counting(*args, corridor_radius_mm, entry_grid_mm, body_convergence_window, **kwargs):
        tried.append((corridor_radius_mm * 2, entry_grid_mm, body_convergence_window))
        return generated(
            *args, corridor_radius_mm=corridor_radius_mm, entry_grid_mm=entry_grid_mm,
            body_convergence_window=body_convergence_window, **kwargs
        )

    monkeypatch.setattr(trajectory_optimizer, "generate_candidates", counting)
    monkeypatch.setattr(grader, "evaluate_batch", lambda *args, **kwargs: pytest.fail(
        "An anterior-margin failure reached batch cylinder grading"
    ))
    started = time.perf_counter()
    result = optimize_screw(
        grader, analysis, "left",
        PlannerConfig(anterior_margin_mm=15.0, implant_lengths_mm=(45.0,)),
    )
    elapsed = time.perf_counter() - started

    assert result == []
    assert elapsed <= 10.0, f"optimize_screw took {elapsed:.2f} s"
    assert tried == [
        (diameter, grid, window)
        for grid in (trajectory_optimizer.DEFAULT_ENTRY_GRID_MM, trajectory_optimizer.NARROW_ENTRY_GRID_MM)
        for window in (None, (0.0, 35.0))
        for diameter in (6.5, 6.0, 5.5, 5.0, 4.5, 4.0)
    ]


def test_tip_margin_rejects_trajectories_without_anterior_clearance():
    """The margin is measured along the screw, to the anterior cortex.

    Graded exactly as :func:`optimize_screw` grades it -- from the cortex the
    head sits on, with the along-axis anterior test -- so the default margin
    admits the optimiser's own winner and a 15 mm margin does not.
    """
    ct, mask, analysis = _setup()
    grader = ScrewGrader(mask, ct)
    best = optimize_screw(grader, analysis, "left", PlannerConfig())[0]
    entries, targets = best.entry[None, :], best.target[None, :]
    lengths = np.array([best.length])
    direction = (best.target - best.entry) / best.length
    batch = grader.evaluate_batch(
        entries, targets, best.diameter, LABEL, side="left",
        entry_zone_mm=ENTRY_ZONE_MM,
    )
    tip = grader.evaluate_batch(
        targets - direction * TIP_SEGMENT_MM, targets, best.diameter, LABEL
    )
    args = (batch, entries, targets, lengths, best.diameter, analysis, "left")

    def clear(config):
        return anterior_margin_clear(
            grader, targets, direction[None, :], LABEL, config.anterior_margin_mm
        )

    default, strict = PlannerConfig(), PlannerConfig(anterior_margin_mm=15.0)
    assert score_candidates(
        *args, default, OptimizerWeights(), tip_batch=tip, anterior_clear=clear(default)
    )
    assert score_candidates(
        *args, strict, OptimizerWeights(), tip_batch=tip, anterior_clear=clear(strict)
    ) == []


def _flat_candidate(min_wall_mm):
    """One synthetic anterior trajectory with a chosen wall measurement."""
    return BatchResult(
        breach_mm=np.zeros(1),
        min_wall_mm=np.array([float(min_wall_mm)]),
        mean_hu=np.array([300.0]),
        min_hu=np.array([300.0]),
    )


def test_the_tip_margin_follows_the_named_relief_not_the_wall_clearance():
    """I2: the anterior tip test was calibrated at 3 mm and must stay there.

    It used to read ``anterior_margin_mm - wall_clearance_mm``, so W7's change
    of the clearance default from 1.0 to 0.0 silently tightened every side's
    anterior margin from 3.0 to 4.0 mm.  A tip with exactly the calibrated
    3.0 mm of wall must now survive at every clearance setting.
    """
    _ct, _mask, analysis = _setup()
    entries = np.array([[60.0, 58.0, 32.0]])
    targets = np.array([[60.0, 28.0, 32.0]])
    lengths = np.array([30.0])
    tip = _flat_candidate(PlannerConfig().anterior_margin_mm - TIP_MARGIN_RELIEF_MM)

    for clearance in (0.0, 1.0, 2.0):
        config = PlannerConfig(wall_clearance_mm=clearance)
        ranked = score_candidates(
            _flat_candidate(2.0), entries, targets, lengths, 6.0, analysis, "left",
            config, OptimizerWeights(), tip_batch=tip,
        )
        assert ranked, f"the clearance of {clearance} mm moved the anterior margin"

    # ...and one tenth of a millimetre short of it is still rejected.
    assert score_candidates(
        _flat_candidate(2.0), entries, targets, lengths, 6.0, analysis, "left",
        PlannerConfig(), OptimizerWeights(),
        tip_batch=_flat_candidate(
            PlannerConfig().anterior_margin_mm - TIP_MARGIN_RELIEF_MM - 0.1
        ),
    ) == []


# ------------------------------------------------------------------- behaviour
def test_diameter_steps_down_when_recommendation_does_not_fit():
    ct, mask, analysis = _setup()
    analysis.left_pedicle_width = 9.0  # Explicit diameter fixture for this test.
    grader = ScrewGrader(mask, ct)
    planner = make_planner(grader, PlannerConfig())
    recommended = planner._compute_diameter(analysis.left_pedicle_width, analysis.vertebra.name)
    assert recommended == 6.5
    best = optimize_screw(grader, analysis, "left", PlannerConfig())[0]
    assert best.diameter == 6.0
    assert "Diameter reduced from 6.5 to 6.0 mm after trajectory checks" in best.warnings


def test_right_side_convergence_is_mirrored():
    ct, mask, analysis = _setup()
    grader = ScrewGrader(mask, ct)
    left = optimize_screw(grader, analysis, "left", PlannerConfig())[0]
    right = optimize_screw(grader, analysis, "right", PlannerConfig())[0]
    assert left.convergence_deg > 0.0 and right.convergence_deg > 0.0
    assert right.convergence_deg == pytest.approx(left.convergence_deg)
    assert left.target[0] - left.entry[0] < 0.0     # left pedicle aims toward -X
    assert right.target[0] - right.entry[0] > 0.0   # right pedicle aims toward +X


def test_density_weight_reorders_scored_candidates():
    """Score ordering on a synthetic batch: denser but shorter can outrank longer."""
    ct, mask, analysis = _setup()
    entries = np.array([[60.0, 58.0, 32.0], [60.0, 58.0, 32.0]])
    targets = np.array([[60.0, 28.0, 32.0], [60.0, 33.0, 32.0]])
    lengths = np.array([30.0, 25.0])                    # long/sparse, then short/dense
    batch = BatchResult(
        breach_mm=np.zeros(2),
        min_wall_mm=np.array([2.0, 2.0]),
        mean_hu=np.array([200.0, 600.0]),
        min_hu=np.array([200.0, 600.0]),
    )
    args = (batch, entries, targets, lengths, 6.0, analysis, "left", PlannerConfig())
    ignored = score_candidates(*args, OptimizerWeights(density=0.0))
    weighted = score_candidates(*args, OptimizerWeights(density=3.0))
    assert [c.length for c in ignored] == [30.0, 25.0]   # length alone decides
    assert [c.length for c in weighted] == [25.0, 30.0]  # density overturns it
    assert weighted[0].mean_hu == 600.0


def test_grader_without_ct_still_yields_candidates():
    _ct, mask, analysis = _setup()
    ranked = optimize_screw(ScrewGrader(mask), analysis, "left", PlannerConfig())
    assert ranked
    assert math.isnan(ranked[0].mean_hu)
    assert ranked[0].components["density"] == 0.0


def test_missing_ct_is_warned_once_per_grader(caplog):
    """Each CT-less study warns once; a second study is not silently downgraded."""
    _ct, mask, analysis = _setup()
    config = PlannerConfig()

    with caplog.at_level(logging.WARNING, logger="src.core.trajectory_optimizer"):
        for _ in range(2):                       # two distinct short-lived graders
            optimize_screw(ScrewGrader(mask), analysis, "left", config)
        reused = ScrewGrader(mask)               # one grader, graded twice
        optimize_screw(reused, analysis, "left", config)
        optimize_screw(reused, analysis, "right", config)

    warned = [r for r in caplog.records if "has no CT" in r.getMessage()]
    assert len(warned) == 3


def test_a_prebuilt_planner_gives_the_same_ranking():
    """Reusing a planner must save the volume copy, not change the answer."""
    ct, mask, analysis = _setup()
    grader = ScrewGrader(mask, ct)
    config = PlannerConfig()

    fresh = optimize_screw(grader, analysis, "left", config)
    reused = optimize_screw(
        grader, analysis, "left", config, planner=make_planner(grader, config)
    )

    assert fresh and len(fresh) == len(reused)
    for a, b in zip(fresh, reused, strict=True):
        assert a.score == b.score
        assert a.diameter == b.diameter
        np.testing.assert_array_equal(a.entry, b.entry)
        np.testing.assert_array_equal(a.target, b.target)


def test_plan_all_optimized_does_not_build_a_planner_per_pedicle(monkeypatch):
    from src.core import trajectory_optimizer
    from src.core.auto_screw_planner import AutoScrewPlanner

    ct, mask, analysis = _setup()
    built = []
    real = trajectory_optimizer.make_planner
    monkeypatch.setattr(
        trajectory_optimizer,
        "make_planner",
        lambda *args, **kwargs: (built.append(1), real(*args, **kwargs))[1],
    )

    planner = AutoScrewPlanner(ct, mask, config=PlannerConfig(mode="optimizer"))
    screws = planner.plan_all([analysis])

    assert screws
    assert built == []      # the planner lent itself to every pedicle


def test_plan_all_optimized_reuses_mask_only_planner_on_matching_grid(monkeypatch):
    from src.core import trajectory_optimizer
    from src.core.auto_screw_planner import AutoScrewPlanner

    ct, mask, analysis = _setup()
    grader = ScrewGrader(mask)
    config = PlannerConfig(mode="optimizer")
    matching = make_planner(grader, config)
    ct.SetOrigin((ct.GetOrigin()[0] + 1e-8, *ct.GetOrigin()[1:]))
    mismatched = AutoScrewPlanner(ct, grader.mask_image(), grader=grader, config=config)
    built = []
    real = trajectory_optimizer.make_planner

    def record_build(*args, **kwargs):
        planner = real(*args, **kwargs)
        built.append(planner)
        return planner

    monkeypatch.setattr(trajectory_optimizer, "make_planner", record_build)

    reused = matching.plan_all([analysis])
    assert built == []
    separate = mismatched.plan_all([analysis])
    assert len(built) == 2
    assert all(planner is not mismatched for planner in built)
    assert {screw.side for screw in reused} == {"left", "right"}
    assert all("score_components" in screw.metrics for screw in reused + separate)
    assert not matching.skipped_sides and not mismatched.skipped_sides
    np.testing.assert_equal([vars(screw) for screw in reused], [vars(screw) for screw in separate])


# ------------------------------------------------------------- narrow pedicles
def _narrow_setup(**phantom_kwargs):
    """The narrow phantom plus a matching CT and its analysis."""
    from tests.test_pedicle_analyzer import _make_narrow_pedicle_phantom

    mask = _make_narrow_pedicle_phantom(**phantom_kwargs)
    arr = sitk.GetArrayFromImage(mask)
    ct = sitk.GetImageFromArray(np.where(arr > 0, 300, -50).astype(np.int16))
    ct.CopyInformation(mask)
    analyzer = PedicleAnalyzer(mask)
    analysis = analyzer.analyze_pedicle(analyzer.get_available_vertebrae()[0])
    return ct, mask, analysis


@pytest.mark.parametrize("side", ["left", "right"])
def test_a_narrow_pedicle_has_no_contained_trajectory(side):
    """Without the narrow mode the 3.5 mm corridor simply has no answer."""
    ct, mask, analysis = _narrow_setup()

    assert optimize_screw(ScrewGrader(mask, ct), analysis, side, PlannerConfig()) == []


@pytest.mark.parametrize("side", ["left", "right"])
def test_the_default_accepts_no_narrow_breach(side):
    """Owner policy: a narrow side gets no in-out-in screw unless the user opts in.

    Every 4.0 mm trajectory through this phantom breaches laterally by 1.5 mm,
    so under the default "A only" there is nothing to rank.
    """
    ct, mask, analysis = _narrow_setup()

    assert optimize_screw(
        ScrewGrader(mask, ct), analysis, side, PlannerConfig(), narrow=True
    ) == []


@pytest.mark.parametrize("side", ["left", "right"])
def test_the_narrow_mode_protects_the_medial_wall(side):
    ct, mask, analysis = _narrow_setup()
    config = PlannerConfig(accepted_breach_grade="B")

    ranked = optimize_screw(
        ScrewGrader(mask, ct), analysis, side, config, narrow=True
    )

    assert ranked
    best = ranked[0]
    assert best.diameter == pytest.approx(4.5)
    assert best.medial_breach_mm == 0.0
    assert best.craniocaudal_breach_mm == 0.0
    assert 0.0 < best.lateral_breach_mm < config.lateral_breach_limit_mm
    # The corridor was pushed away from the canal, so the head sits lateral of
    # the isthmus centre.
    centre = (
        analysis.left_pedicle_center if side == "left" else analysis.right_pedicle_center
    )
    medial_sign = -1.0 if side == "left" else 1.0
    assert medial_sign * (best.entry[0] - centre[0]) < -0.5
    assert best.components.keys() == {
        "safety", "density", "length", "endplate", "lateral"
    }
    assert best.components["safety"] == pytest.approx(
        min(best.medial_wall_mm, SAFETY_CAP_MM) / SAFETY_CAP_MM
    )


def _stepped_narrow_setup():
    """A narrow phantom whose candidates breach laterally by *different* amounts.

    The default phantom admits a 4.0 mm screw at exactly one height and one
    lateral offset, so every feasible candidate breaches by the same 1.5 mm and
    a cap could only take all of them or none -- which would make a cap test
    vacuous.  Padding the lateral cortex of the caudal half by 1 mm, in a
    corridor tall enough for the sweep's craniocaudal offsets to matter, spreads
    the survivors over several lateral breaches at an unchanged medial wall.
    """
    return _narrow_setup(half_height_mm=6.0, lateral_relief_mm=1.0)


def test_every_narrow_candidate_respects_the_accepted_grade():
    """The grade is a hard bound, and it is load-bearing: it removes candidates."""
    ct, mask, analysis = _stepped_narrow_setup()
    grader = ScrewGrader(mask, ct)

    # Candidate counts isolate the breach cap at one fixed diameter.
    ranked = {
        grade: optimize_screw(
            grader,
            analysis,
            "left",
            PlannerConfig(accepted_breach_grade=grade, implant_diameters_mm=(4.0,)),
            narrow=True,
            top_k=100000,
        )
        for grade in ("A", "B", "C")
    }

    for grade, candidates in ranked.items():
        assert candidates, "the grade test must not pass over an empty candidate list"
        assert all(c.medial_breach_mm == 0.0 for c in candidates)
        assert all(c.craniocaudal_breach_mm == 0.0 for c in candidates)
        accepted = PlannerConfig(accepted_breach_grade=grade).accepted_grades
        assert all(
            ScrewGrader.grade_from_breach(c.lateral_breach_mm) in accepted
            for c in candidates
        )
    assert {c.lateral_breach_mm for c in ranked["A"]} == {0.0}
    assert 1.5 in {round(c.lateral_breach_mm, 2) for c in ranked["B"]}
    assert any(c.lateral_breach_mm >= 2.0 for c in ranked["C"])
    # Each step really does admit more, rather than the bound being satisfied
    # vacuously by geometry that could never exceed it.
    assert len(ranked["A"]) < len(ranked["B"]) < len(ranked["C"])


@pytest.mark.parametrize("grade, survivors", [
    ("A", [0.0]),
    ("B", [0.0, 1.5]),
    ("C", [0.0, 1.5, 2.0, 2.5, 3.0]),
])
def test_the_narrow_lateral_bound_follows_the_grade_edges(grade, survivors):
    """Exactly 2.0 mm is grade C and exactly 4.0 mm grade D, as in grade_from_breach.

    The last two rows breach medially and craniocaudally with no lateral breach
    at all; no setting accepts either on a narrow side.
    """
    _ct, _mask, analysis = _setup()
    lateral = np.array([0.0, 1.5, 2.0, 2.5, 3.0, 4.0, 4.5, 0.0, 0.0])
    medial = np.zeros(lateral.size)
    medial[-2] = 0.5
    craniocaudal = np.zeros(lateral.size)
    craniocaudal[-1] = 0.5
    count = lateral.size
    batch = BatchResult(
        breach_mm=np.maximum(lateral, np.maximum(medial, craniocaudal)),
        min_wall_mm=np.zeros(count),
        mean_hu=np.full(count, 300.0),
        min_hu=np.full(count, 300.0),
        medial_breach_mm=medial,
        lateral_breach_mm=lateral,
        craniocaudal_breach_mm=craniocaudal,
        medial_wall_mm=np.ones(count),
    )

    ranked = score_candidates(
        batch,
        np.tile([60.0, 58.0, 32.0], (count, 1)),
        np.tile([60.0, 28.0, 32.0], (count, 1)),
        np.full(count, 30.0),
        4.0, analysis, "left",
        PlannerConfig(accepted_breach_grade=grade), DEFAULT_WEIGHTS, narrow=True,
    )

    assert sorted(c.lateral_breach_mm for c in ranked) == survivors
    assert all(c.medial_breach_mm == 0.0 for c in ranked)
    assert all(c.craniocaudal_breach_mm == 0.0 for c in ranked)


def test_the_lateral_term_prefers_the_smaller_breach():
    """At an equal medial wall the cheaper lateral breach wins the tie."""
    ct, mask, analysis = _setup()
    entries = np.array([[60.0, 58.0, 32.0], [60.0, 58.0, 32.0]])
    targets = np.array([[60.0, 28.0, 32.0], [60.0, 28.0, 32.0]])
    lengths = np.array([30.0, 30.0])
    batch = BatchResult(                                # identical but for lateral
        breach_mm=np.array([1.5, 0.5]),
        min_wall_mm=np.zeros(2),
        mean_hu=np.array([300.0, 300.0]),
        min_hu=np.array([300.0, 300.0]),
        medial_breach_mm=np.zeros(2),
        lateral_breach_mm=np.array([1.5, 0.5]),
        craniocaudal_breach_mm=np.zeros(2),
        medial_wall_mm=np.array([1.0, 1.0]),
    )

    ranked = score_candidates(
        batch, entries, targets, lengths, 4.0, analysis, "left",
        PlannerConfig(accepted_breach_grade="B"), DEFAULT_WEIGHTS, narrow=True,
    )

    assert [c.lateral_breach_mm for c in ranked] == [0.5, 1.5]
    assert ranked[0].components["safety"] == ranked[1].components["safety"]
    assert ranked[0].components["lateral"] == pytest.approx(0.75)
    assert ranked[1].components["lateral"] == pytest.approx(0.25)


def test_an_implausibly_wide_measurement_uses_the_level_preset():
    ct, mask, analysis = _setup()
    grader = ScrewGrader(mask, ct)
    analysis.left_pedicle_width = 25.0
    analysis.width_flags["left"] = "implausible"

    ranked = optimize_screw(grader, analysis, "left", PlannerConfig(), narrow=True)

    assert ranked
    assert all(4.0 < c.diameter <= 6.5 and c.breach_mm == 0.0 for c in ranked)


def test_a_normal_pedicle_is_unchanged_by_the_narrow_plumbing():
    """narrow=False must reproduce today's answer on the anatomical phantom."""
    ct, mask, analysis = _setup()
    grader = ScrewGrader(mask, ct)

    best = optimize_screw(grader, analysis, "left", PlannerConfig())[0]

    assert best.breach_mm == 0.0
    assert best.components.keys() == {
        "safety", "density", "length", "endplate", "centering"
    }
    assert best.medial_breach_mm == 0.0 and best.lateral_breach_mm == 0.0
    assert best.medial_wall_mm >= best.min_wall_mm - 1e-9


def _tilted_setup(tilt_deg=10.0):
    """Tilted-endplate phantom + flat CT + analysis, for the endplate tests."""
    mask = _make_tilted_endplate_phantom(tilt_deg=tilt_deg)
    arr = sitk.GetArrayFromImage(mask)
    ct = sitk.GetImageFromArray(np.where(arr > 0, 300, -50).astype(np.int16))
    ct.CopyInformation(mask)
    analyzer = PedicleAnalyzer(mask)
    analysis = analyzer.analyze_pedicle(analyzer.get_available_vertebrae()[0])
    return ct, mask, analysis


def _endplate_angles(candidates, analysis):
    return [
        endplate_angle_deg(c.entry, c.target, analysis.upper_endplate_normal)
        for c in candidates
    ]


def test_endplate_band_holds_every_candidate_inside_the_tolerance():
    """Without the band this phantom yields trajectories 14 degrees off."""
    ct, mask, analysis = _tilted_setup()
    assert endplate_slope_deg(analysis.upper_endplate_normal) == pytest.approx(10.0, abs=1.5)

    ranked = optimize_screw(
        ScrewGrader(mask, ct), analysis, "left", PlannerConfig(), top_k=500
    )

    assert ranked
    angles = _endplate_angles(ranked, analysis)
    assert max(abs(a) for a in angles) <= 10.0 + 1e-6
    assert not any(w.startswith(ENDPLATE_BAND_RELAXED_PREFIX) for w in ranked[0].warnings)


def test_recentred_sweep_covers_the_band_symmetrically():
    """The generated grid brackets the endplate direction instead of the axis.

    Measured on this phantom (independent of the corridor radius): centred on
    the pedicle axis the grid spans -19.37 to +0.63 degrees of endplate angle;
    centred on the endplate it spans -10.0 to +10.0.
    """
    ct, mask, analysis = _tilted_setup()
    grader = ScrewGrader(mask, ct)
    normal = analysis.upper_endplate_normal

    on_entries, on_targets, _ = generate_candidates(
        grader, analysis, "left", PlannerConfig(), corridor_radius_mm=2.5
    )
    off_entries, off_targets, _ = generate_candidates(
        grader, analysis, "left", PlannerConfig(endplate_parallel=False), corridor_radius_mm=2.5
    )
    on_angles = [endplate_angle_deg(e, t, normal) for e, t in zip(on_entries, on_targets, strict=True)]
    off_angles = [endplate_angle_deg(e, t, normal) for e, t in zip(off_entries, off_targets, strict=True)]

    assert max(on_angles) > max(off_angles) + 4.0
    assert min(on_angles) > min(off_angles) + 4.0
    assert max(on_angles) == pytest.approx(-min(on_angles), abs=1.0)


def test_recentred_sweep_reaches_trajectories_parallel_to_a_tilted_endplate():
    """Because the band is populated, the winner is very nearly parallel.

    On the axis-centred grid the best feasible 7.0 mm candidate sits 4.4 degrees
    caudal of the endplate; with the sweep recentred it sits 0.1 degrees off.
    """
    ct, mask, analysis = _tilted_setup()

    ranked = optimize_screw(
        ScrewGrader(mask, ct), analysis, "left", PlannerConfig(), top_k=500
    )

    best = endplate_angle_deg(ranked[0].entry, ranked[0].target, analysis.upper_endplate_normal)
    assert abs(best) <= 2.0


def test_endplate_option_off_leaves_the_component_neutral_and_the_band_open():
    ct, mask, analysis = _tilted_setup()
    grader = ScrewGrader(mask, ct)
    config = PlannerConfig(endplate_parallel=False)

    ranked = optimize_screw(grader, analysis, "left", config, top_k=500)

    assert ranked
    assert all(c.components["endplate"] == pytest.approx(1.0) for c in ranked)
    # Not banded: this phantom's un-recentred sweep reaches 14 degrees off.
    assert max(abs(a) for a in _endplate_angles(ranked, analysis)) > 10.0


def test_neutral_endplate_component_does_not_change_the_ranking():
    """Setting the component to 1.0 for everyone must be rank-neutral, which is
    what makes "off" equivalent to today's behaviour on a flat phantom."""
    ct, mask, analysis = _tilted_setup()
    grader = ScrewGrader(mask, ct)
    config = PlannerConfig(endplate_parallel=False)

    with_weight = optimize_screw(grader, analysis, "left", config, OptimizerWeights(), top_k=5)
    without_weight = optimize_screw(
        grader, analysis, "left", config, OptimizerWeights(endplate=0.0), top_k=5
    )

    assert np.allclose(with_weight[0].entry, without_weight[0].entry)
    assert np.allclose(with_weight[0].target, without_weight[0].target)


@pytest.mark.parametrize("side", ["left", "right"])
def test_endplate_band_measures_the_true_angle_on_a_coronally_tilted_endplate(side):
    """A scoliotic level: the endplate is tilted 10 degrees coronally.

    Measured as craniocaudal elevation minus the endplate's sagittal slope, a
    trajectory lying exactly in the plane at 20 degrees convergence reads about
    3.5 degrees off -- caudal on one side, cranial on the other -- so a 2 degree
    band rejected it and admitted a 5 degree-off one instead (or relaxed).  The
    band now uses the same exact angle to the plane as the endplate objective.
    """
    _ct, _mask, analysis = _setup()
    tilt = math.radians(10.0)
    normal = np.array([-math.sin(tilt), 0.0, math.cos(tilt)])
    analysis.upper_endplate_normal = normal
    medial = -1.0 if side == "left" else 1.0
    convergence = math.radians(20.0)
    heading = np.array([medial * math.sin(convergence), -math.cos(convergence), 0.0])
    parallel = math.atan2(-float(heading @ normal), float(normal[2]))
    assert abs(math.degrees(parallel)) > 3.0     # what the old band misjudged

    def direction(off_plane_deg):
        elevation = parallel + math.radians(off_plane_deg)
        return heading * math.cos(elevation) + np.array([0.0, 0.0, math.sin(elevation)])

    entries = np.array([[60.0, 58.0, 32.0], [60.0, 58.0, 32.0]])
    targets = entries + 40.0 * np.array([direction(0.0), direction(5.0)])
    batch = BatchResult(
        breach_mm=np.zeros(2),
        min_wall_mm=np.full(2, 2.0),
        mean_hu=np.full(2, 300.0),
        min_hu=np.full(2, 300.0),
    )

    ranked = score_candidates(
        batch, entries, targets, np.array([40.0, 40.0]), 6.0, analysis, side,
        PlannerConfig(endplate_tolerance_deg=2.0), OptimizerWeights(),
    )

    assert len(ranked) == 1
    assert np.allclose(ranked[0].target, targets[0])
    assert not ranked[0].warnings
    assert ranked[0].components["endplate"] == pytest.approx(1.0)


def test_endplate_band_relaxed_warning_formats_a_fractional_tolerance():
    """The ``:g`` formatting must not truncate a non-integer tolerance."""
    assert "±12.5°" in endplate_band_relaxed_warning(12.5)


def test_impossible_band_is_relaxed_with_a_warning_instead_of_dropping_the_side():
    ct, mask, analysis = _tilted_setup()
    config = PlannerConfig(endplate_tolerance_deg=0.0)

    ranked = optimize_screw(ScrewGrader(mask, ct), analysis, "left", config, top_k=500)

    assert ranked, "a band nothing satisfies must not cost the side its screw"
    warning = endplate_band_relaxed_warning(0.0)
    assert warning == "Endplate band relaxed: no trajectory within ±0° of the upper endplate"
    assert all(warning in c.warnings for c in ranked)


def test_flat_phantom_without_an_endplate_normal_is_unaffected():
    """The band and the recentring are no-ops when there is no plane to use."""
    ct, mask, analysis = _setup()
    analysis.upper_endplate_normal = None

    ranked = optimize_screw(ScrewGrader(mask, ct), analysis, "left", PlannerConfig(), top_k=10)

    assert ranked
    assert all(c.components["endplate"] == pytest.approx(1.0) for c in ranked)
    assert not any(w.startswith(ENDPLATE_BAND_RELAXED_PREFIX) for w in ranked[0].warnings)


def test_endplate_band_follows_the_reference_normal():
    """A resolved 'neighbours' reference bands candidates against itself, not
    the level's own (untrustworthy) fit.

    ``_tilted_setup``'s own fit is about 10 degrees; the reference here is
    fixed 15 degrees below it, well outside the default tolerance, so a
    candidate list still banded against the *own* normal would fail this.
    (The offset is taken downward, not upward: the pedicle axis in this
    phantom is already close to the +20 degree recentring limit on the high
    side, so a reference much *above* the own fit cannot be reached at all.)
    """
    ct, mask, analysis = _tilted_setup()
    own_slope = endplate_slope_deg(analysis.upper_endplate_normal)
    reference_slope = own_slope - 15.0
    reference_normal = np.array(
        [
            0.0,
            math.sin(math.radians(reference_slope)),
            math.cos(math.radians(reference_slope)),
        ]
    )
    analysis.endplate_reference = "neighbours"
    analysis.reference_endplate_normal = reference_normal
    analysis.endplate_reference_levels = ("T12", "L3")
    config = PlannerConfig()

    ranked = optimize_screw(ScrewGrader(mask, ct), analysis, "left", config, top_k=500)

    assert ranked
    for candidate in ranked:
        cc = craniocaudal_angle_deg(candidate.entry, candidate.target)
        assert abs(cc - reference_slope) <= config.endplate_tolerance_deg + 1e-6


@pytest.mark.parametrize(
    "side, entry, target",
    [
        (
            "left",
            [60.71789405721029, 61.452946737555955, 32.0],
            [56.14947732950848, 26.75237658947259, 32.0],
        ),
        (
            "right",
            [29.282105942789716, 61.452946737555955, 32.0],
            [33.85052267049152, 26.75237658947259, 32.0],
        ),
    ],
)
def test_endplate_option_off_preserves_the_winning_trajectory(side, entry, target):
    """With the option off the chosen screw is bit-for-bit what it was before W8.

    The literals moved once since, when the anterior tip test was decoupled from
    the wall clearance (:data:`TIP_MARGIN_RELIEF_MM`): the restored 3 mm margin
    admits the 6.0 mm implant this phantom used to have to step past.  They
    moved again when heads were seated on the dorsal cortex and the anterior
    margin was measured along the screw: the same trajectory's head is now
    2 mm further back on the cortex and the screw is 35 mm instead of 25.

    Only the *winner* is pinned, not the whole ranked list: with the option off
    every candidate scores a neutral 1.0 for the endplate component, which adds
    the same constant to every score and so reorders the tail wherever two
    candidates previously tied.  ``optimize_construct`` can see that tail, so
    the pin deliberately stops at ``[0]``.
    """
    ct, mask, analysis = _setup()
    config = PlannerConfig(endplate_parallel=False)

    best = optimize_screw(ScrewGrader(mask, ct), analysis, side, config)[0]

    assert best.entry == pytest.approx(entry)
    assert best.target == pytest.approx(target)
    assert best.score == pytest.approx(1.2606060606060605)


# -------------------------------------------------- convergence recentring
def _rotate_axis_about_z(analysis, side, degrees):
    """Point one pedicle axis ``degrees`` medially, leaving the phantom alone.

    A mis-fitted or genuinely oblique pedicle axis is the real-world version of
    this; rotating the analysis is the phantom-scale equivalent and keeps the
    corridor the optimiser has to find exactly where it was.
    """
    radians = math.radians(degrees)
    medial_sign = -1.0 if side == "left" else 1.0
    # Posterior-pointing, so the insertion direction ``-axis`` converges by
    # ``degrees`` toward the midline.
    axis = np.array(
        [-medial_sign * math.sin(radians), math.cos(radians), 0.0], dtype=float
    )
    setattr(analysis, f"{side}_pedicle_axis", axis)
    return axis


def _base_convergence(analysis, side):
    """The measured convergence of the pedicle axis's own insertion direction."""
    from src.core.trajectory_optimizer import _side_data, _unit

    posterior = _unit(_side_data(analysis, side)[1])
    if posterior[1] < 0.0:
        posterior = -posterior
    return float(_trajectory_angles(-posterior[None, :], side)[0][0])


@pytest.mark.parametrize("side", ["left", "right"])
def test_a_strongly_converging_axis_still_yields_feasible_candidates(side):
    """The sweep is an offset from the axis; the filter is on the measurement.

    With the pedicle axis rotated 50 degrees medially the unshifted sweep put
    every candidate at 45-85 degrees of *measured* convergence, outside the
    configured [-5, 35] window, so ``score_candidates`` rejected the whole
    grid and the side fell through to the legacy fallback.  Recentring the
    sweep on the axis's own convergence puts the measured angles back in the
    window without changing the window itself.
    """
    ct, mask, analysis = _setup()
    _rotate_axis_about_z(analysis, side, 50.0)
    assert _base_convergence(analysis, side) == pytest.approx(50.0)
    config = PlannerConfig()

    ranked = optimize_screw(ScrewGrader(mask, ct), analysis, side, config)

    assert ranked, "a converging axis must not empty the candidate pool"
    assert all(
        config.min_convergence_deg - 1e-6
        <= c.convergence_deg
        <= config.max_convergence_deg + 1e-6
        for c in ranked
    )


def test_the_recentred_sweep_brackets_the_configured_window():
    """The generated grid spans the window as *measured*, not as an offset."""
    ct, mask, analysis = _setup()
    _rotate_axis_about_z(analysis, "left", 50.0)
    config = PlannerConfig()

    entries, targets, _lengths = generate_candidates(
        grader := ScrewGrader(mask, ct), analysis, "left", config, corridor_radius_mm=2.5
    )
    assert grader is not None and entries.shape[0] > 0
    measured, _cc = _trajectory_angles(targets - entries, "left")

    assert measured.min() == pytest.approx(config.min_convergence_deg, abs=2.5)
    assert measured.max() == pytest.approx(config.max_convergence_deg, abs=2.5)


def test_an_anteroposterior_axis_is_not_recentred_at_all():
    """The anatomical phantom's axis is +Y, so the shift is exactly zero.

    This is what keeps the pinned winners in this file unchanged by the
    recentring: it only moves a grid whose axis converges on its own.
    """
    ct, mask, analysis = _setup()
    config = PlannerConfig(endplate_parallel=False)
    assert _base_convergence(analysis, "left") == pytest.approx(0.0)

    best = optimize_screw(ScrewGrader(mask, ct), analysis, "left", config)[0]

    assert best.entry == pytest.approx([60.71789405721029, 61.452946737555955, 32.0])
    assert best.target == pytest.approx([56.14947732950848, 26.75237658947259, 32.0])


def test_the_convergence_recentring_is_clamped():
    """An axis 80 degrees off the sagittal plane is a mis-fit, not an anatomy.

    Past the clamp the grid would be aimed across the vertebral body rather
    than down the corridor, so the shift stops at
    ``MAX_CONVERGENCE_RECENTRE_DEG`` and the side is allowed to fail.
    """
    ct, mask, analysis = _setup()
    _rotate_axis_about_z(analysis, "left", 80.0)
    config = PlannerConfig()
    grader = ScrewGrader(mask, ct)

    entries, targets, _lengths = generate_candidates(
        grader, analysis, "left", config, corridor_radius_mm=2.5
    )

    assert entries.shape[0] > 0
    measured, _cc = _trajectory_angles(targets - entries, "left")
    # 80 degrees of axis less the 60 degree clamp leaves the sweep 20 degrees
    # medial of the configured window.
    shortfall = 80.0 - MAX_CONVERGENCE_RECENTRE_DEG
    assert measured.min() == pytest.approx(
        config.min_convergence_deg + shortfall, abs=2.5
    )


# ------------------------------------------------------- convergence spread
def test_convergence_spread_is_zero_below_two_screws():
    from src.core.trajectory_optimizer import convergence_spread_deg

    assert convergence_spread_deg([]) == pytest.approx(0.0)
    assert convergence_spread_deg([12.0]) == pytest.approx(0.0)
    assert convergence_spread_deg([12.0, 12.0, 12.0]) == pytest.approx(0.0)


def test_convergence_spread_without_levels_is_rms_about_the_median():
    from src.core.trajectory_optimizer import convergence_spread_deg

    # median 10 -> deviations -5, 0, +5
    assert convergence_spread_deg([5.0, 10.0, 15.0]) == pytest.approx(math.sqrt(50.0 / 3.0))


def test_convergence_deviations_report_each_screws_offset():
    from src.core.trajectory_optimizer import convergence_deviations_deg

    assert convergence_deviations_deg([5.0, 10.0, 15.0]) == pytest.approx([-5.0, 0.0, 5.0])


def test_s1_is_excluded_from_the_convergence_term():
    from src.core.trajectory_optimizer import (
        convergence_deviations_deg,
        convergence_spread_deg,
    )

    angles = [10.0, 10.0, 40.0]
    levels = [28, 27, 26]           # L4, L5, S1 (see pedicle_analyzer.VERTEBRA_LABELS)

    assert convergence_spread_deg(angles, levels) == pytest.approx(0.0)
    assert convergence_deviations_deg(angles, levels)[2] is None
    # Including it would let one sacral screw dominate the whole side.
    assert convergence_spread_deg(angles, levels, exclude_s1=False) == pytest.approx(
        math.sqrt(300.0)
    )


def test_neighbouring_levels_count_double_in_the_median():
    """A construct that steps from 20 deg to 5 deg at L3/L4 is judged locally."""
    from src.core.trajectory_optimizer import (
        convergence_deviations_deg,
        convergence_spread_deg,
    )

    angles = [20.0, 20.0, 20.0, 5.0, 5.0]
    levels = [31, 30, 29, 28, 27]           # L1, L2, L3, L4, L5

    weighted = convergence_spread_deg(angles, levels)
    unweighted = convergence_spread_deg(angles)     # plain median of the whole side

    assert weighted == pytest.approx(math.sqrt(11.25))
    assert unweighted == pytest.approx(math.sqrt(90.0))
    assert weighted < unweighted
    assert convergence_deviations_deg(angles, levels) == pytest.approx(
        [0.0, 0.0, 0.0, -7.5, 0.0]
    )


# ------------------------------------------------- construct harmonisation
def _construct_candidate(entry, convergence_deg, score):
    """A synthetic feasible candidate: only entry, convergence and score matter."""
    from src.core.trajectory_optimizer import Candidate

    entry = np.asarray(entry, dtype=np.float64)
    return Candidate(
        entry=entry,
        target=entry + np.array([0.0, -40.0, 0.0]),
        length=40.0,
        diameter=6.0,
        breach_mm=0.0,
        min_wall_mm=2.0,
        mean_hu=300.0,
        convergence_deg=float(convergence_deg),
        craniocaudal_deg=0.0,
        score=float(score),
        components={},
    )


def test_construct_pulls_convergence_angles_together():
    """A 25 deg outlier moves to 10 deg when a near-best candidate is there."""
    from src.core.trajectory_optimizer import OptimizerWeights, optimize_construct

    per = {
        ("L3", "left"): [
            _construct_candidate([20.0, 30.0, 60.0], 5.0, 1.00),
            _construct_candidate([20.0, 30.0, 60.0], 9.0, 0.95),
        ],
        ("L4", "left"): [
            _construct_candidate([20.0, 30.0, 30.0], 25.0, 1.00),
            _construct_candidate([20.0, 30.0, 30.0], 10.0, 0.95),
        ],
        ("L5", "left"): [_construct_candidate([20.0, 30.0, 0.0], 8.0, 1.00)],
    }
    levels = {("L3", "left"): 29, ("L4", "left"): 28, ("L5", "left"): 27}

    chosen = optimize_construct(per, OptimizerWeights(rod=1.0), levels=levels)

    assert chosen[("L4", "left")].convergence_deg == pytest.approx(10.0)
    assert chosen[("L3", "left")].convergence_deg == pytest.approx(9.0)
    # Safety is never traded past the eligibility floor.
    for key, candidate in chosen.items():
        best = max(c.score for c in per[key])
        assert candidate.score >= 0.9 * best


def test_construct_keeps_the_per_screw_bests_without_a_rod_weight():
    from src.core.trajectory_optimizer import OptimizerWeights, optimize_construct

    per = {
        ("L3", "left"): [
            _construct_candidate([20.0, 30.0, 60.0], 5.0, 1.00),
            _construct_candidate([20.0, 30.0, 60.0], 9.0, 0.95),
        ],
        ("L4", "left"): [
            _construct_candidate([20.0, 30.0, 30.0], 25.0, 1.00),
            _construct_candidate([20.0, 30.0, 30.0], 10.0, 0.95),
        ],
    }
    levels = {("L3", "left"): 29, ("L4", "left"): 28}

    chosen = optimize_construct(per, OptimizerWeights(rod=0.0), levels=levels)

    assert chosen[("L3", "left")].convergence_deg == pytest.approx(5.0)
    assert chosen[("L4", "left")].convergence_deg == pytest.approx(25.0)


def test_construct_leaves_the_sacral_angle_alone():
    """S1 keeps its own best: it is not asked to agree with the lumbar levels."""
    from src.core.trajectory_optimizer import OptimizerWeights, optimize_construct

    per = {
        ("L4", "left"): [_construct_candidate([20.0, 30.0, 60.0], 10.0, 1.00)],
        ("L5", "left"): [_construct_candidate([20.0, 30.0, 30.0], 8.0, 1.00)],
        ("S1", "left"): [
            _construct_candidate([20.0, 30.0, 0.0], 40.0, 1.00),
            _construct_candidate([20.0, 30.0, 0.0], 9.0, 0.95),
        ],
    }
    levels = {("L4", "left"): 28, ("L5", "left"): 27, ("S1", "left"): 26}

    chosen = optimize_construct(per, OptimizerWeights(rod=1.0), levels=levels)

    assert chosen[("S1", "left")].convergence_deg == pytest.approx(40.0)


def test_candidate_pool_keeps_one_trajectory_per_convergence_bin():
    from src.core.trajectory_optimizer import _cover_convergence_bins

    ranked = [_construct_candidate([0.0, 0.0, 0.0], 1.0, 1.00 - 0.01 * i) for i in range(5)]
    ranked.append(_construct_candidate([0.0, 0.0, 0.0], 12.0, 0.50))

    selection = _cover_convergence_bins(ranked, 3)

    assert len(selection) == 3
    assert [c.score for c in selection] == sorted(
        (c.score for c in selection), reverse=True
    )
    assert selection[0].score == pytest.approx(1.00)          # the overall best survives
    assert any(c.convergence_deg == pytest.approx(12.0) for c in selection)


def test_candidate_pool_is_unchanged_when_it_already_fits():
    from src.core.trajectory_optimizer import _cover_convergence_bins

    ranked = [_construct_candidate([0.0, 0.0, 0.0], 1.0, 1.00 - 0.01 * i) for i in range(3)]

    selection = _cover_convergence_bins(ranked, 10)

    # Identity, not equality: Candidate holds numpy arrays, so `==` on two
    # separately built candidates would raise on the ambiguous array truth value.
    assert [id(c) for c in selection] == [id(c) for c in ranked]


# ------------------------------------------------ head on the cortex, tip at the margin
def _walk_inside(grader, start, direction, step=0.25, limit=80.0):
    """How far the centreline stays inside LABEL from ``start`` along ``direction``."""
    travelled = 0.0
    while travelled < limit:
        d_out, _ = grader.distances_at_points(
            (start + direction * (travelled + step))[None, :], LABEL
        )
        if d_out[0] > 0.0:
            return travelled
        travelled += step
    return limit


def test_seat_on_cortex_lands_on_the_last_bone_point_behind_the_seed():
    from src.core.trajectory_optimizer import seat_on_cortex

    ct, mask, analysis = _setup()
    grader = ScrewGrader(mask, ct)
    center = np.asarray(analysis.left_pedicle_center, dtype=np.float64)
    direction = np.array([0.0, -1.0, 0.0])          # anterior

    heads, travel = seat_on_cortex(grader, center[None, :], direction[None, :], LABEL)

    head = heads[0]
    d_here, _ = grader.distances_at_points(head[None, :], LABEL)
    d_behind, _ = grader.distances_at_points((head - direction * 0.5)[None, :], LABEL)
    assert d_here[0] == 0.0                         # still on bone
    assert d_behind[0] > 0.0                        # and nothing behind it
    assert travel[0] == pytest.approx(float(np.linalg.norm(head - center)))


def test_a_seed_outside_the_bone_does_not_move():
    from src.core.trajectory_optimizer import seat_on_cortex

    ct, mask, _analysis = _setup()
    grader = ScrewGrader(mask, ct)
    outside = np.array([[1.0, 1.0, 1.0]])

    heads, travel = seat_on_cortex(grader, outside, np.array([[0.0, -1.0, 0.0]]), LABEL)

    assert heads[0] == pytest.approx(outside[0])
    assert travel[0] == 0.0


def test_the_optimiser_puts_the_head_on_the_dorsal_cortex():
    """The head used to sit where the whole cross-section first fitted.

    On the sample study that was 5 to 21 mm inside the lamina, measured along
    the screw -- which is also why the screws came out at half the length the
    vertebra held.
    """
    ct, mask, analysis = _setup()
    grader = ScrewGrader(mask, ct)
    best = optimize_screw(grader, analysis, "left", PlannerConfig())[0]
    direction = (best.target - best.entry) / best.length

    assert _walk_inside(grader, best.entry, -direction) <= 0.5


def test_the_optimiser_takes_the_longest_screw_that_keeps_the_margin():
    config = PlannerConfig()
    ct, mask, analysis = _setup()
    grader = ScrewGrader(mask, ct)
    best = optimize_screw(grader, analysis, "left", config)[0]
    direction = (best.target - best.entry) / best.length

    ahead = _walk_inside(grader, best.target, direction)
    step = min(
        b - a for a, b in zip(config.implant_lengths_mm[:-1], config.implant_lengths_mm[1:], strict=True)
    )
    # Keeps the margin, and one catalogue step longer would not.
    assert ahead >= config.anterior_margin_mm - 0.5
    assert ahead - step < config.anterior_margin_mm


def test_anterior_margin_clear_is_measured_along_the_axis():
    ct, mask, analysis = _setup()
    grader = ScrewGrader(mask, ct)
    best = optimize_screw(grader, analysis, "left", PlannerConfig())[0]
    direction = (best.target - best.entry) / best.length
    ahead = _walk_inside(grader, best.target, direction)

    inside = anterior_margin_clear(
        grader, best.target[None, :], direction[None, :], LABEL, ahead - 1.0
    )
    too_far = anterior_margin_clear(
        grader, best.target[None, :], direction[None, :], LABEL, ahead + 1.0
    )
    assert inside[0] and not too_far[0]


def test_dorsal_approach_clear_reports_bone_behind_the_head():
    from src.core.trajectory_optimizer import dorsal_approach_clear

    arr = np.zeros((40, 40, 40), dtype=np.uint8)
    arr[5:35, 5:20, 5:35] = LABEL       # the "pedicle" block, y 5..19
    arr[5:35, 24:28, 5:35] = LABEL      # a "lamina" plate behind it, y 24..27
    mask = sitk.GetImageFromArray(arr)
    grader = ScrewGrader(mask)
    direction = np.array([[0.0, -1.0, 0.0]])

    under_lamina = np.array([[20.0, 19.0, 20.0]])   # on the block's back face
    on_the_plate = np.array([[20.0, 27.0, 20.0]])   # on the plate's back face

    assert not dorsal_approach_clear(grader, under_lamina, direction, LABEL)[0]
    assert dorsal_approach_clear(grader, on_the_plate, direction, LABEL)[0]


def test_keep_longest_per_trajectory_drops_the_shorter_siblings():
    from src.core.trajectory_optimizer import Candidate, keep_longest_per_trajectory

    def cand(length, score, entry=(0.0, 0.0, 0.0)):
        entry = np.array(entry, dtype=float)
        return Candidate(
            entry=entry, target=entry + np.array([0.0, -length, 0.0]),
            length=length, diameter=6.0, breach_mm=0.0, min_wall_mm=2.0,
            mean_hu=300.0, convergence_deg=0.0, craniocaudal_deg=0.0,
            score=score, components={},
        )

    kept = keep_longest_per_trajectory(
        [cand(30.0, 1.5), cand(45.0, 1.2), cand(40.0, 1.3), cand(35.0, 1.0, entry=(5.0, 0.0, 0.0))]
    )

    assert sorted(c.length for c in kept) == [35.0, 45.0]
    # Best first, among what survived.
    assert [c.score for c in kept] == sorted((c.score for c in kept), reverse=True)


def test_facet_filter_precedes_endplate_band_and_penalty_is_in_breakdown():
    from tests.test_breach_classification import _two_level

    _, _, analysis = _setup()
    analysis.upper_endplate_normal = np.array([0.0, 0.0, 1.0])
    grader = ScrewGrader(_two_level())
    entries = np.array([[30.0, 48.0, z] for z in (20.0, 34.0, 36.0)])
    targets = entries + np.array([[0.0, -30.0, -8.0], [0.0, -30.0, -8.0], [0.0, -30.0, 0.0]])
    lengths = np.linalg.norm(targets - entries, axis=1)
    batch = BatchResult(np.zeros(3), np.ones(3), np.full(3, 300.0), np.full(3, 300.0))
    config = PlannerConfig(endplate_tolerance_deg=5.0)
    weights = OptimizerWeights(safety=2.0)
    ranked = score_candidates(
        batch, entries, targets, lengths, 2.0, analysis, "left", config, weights,
        grader=grader,
    )

    assert {c.entry[2] for c in ranked} == {20.0, 34.0}
    assert all(endplate_band_relaxed_warning(5.0) in c.warnings for c in ranked)
    contacting = next(c for c in ranked if c.entry[2] == 34.0)
    assert contacting.components["facet"] == pytest.approx(-0.25)
    assert contacting.score == pytest.approx(
        sum(getattr(weights, name) * value for name, value in contacting.components.items()
            if name != "facet") - 0.25 * weights.safety
    )


def _l5_length_phantom():
    zz, yy, xx = np.ogrid[:42, :65, :66]
    # At x=32 the body's front and rear voxel faces lie at y=5 and y=40.
    # Its curved anterior wall and slanted posterior wall vary across x.
    body = ((xx >= 10) & (xx <= 55) & (zz >= 8) & (zz <= 32)
            & (yy >= 6 + ((xx - 30) ** 2 // 100)) & (yy <= 40 + (32 - xx) // 4))
    pedicle = ((abs(xx - 32) <= 4) & (abs(zz - 20) <= 4) & (yy >= 38) & (yy <= 55))
    mask = sitk.GetImageFromArray(np.where(body | pedicle, 27, 0).astype(np.uint8))
    mask.SetOrigin((0.0, -0.5, 0.0))
    ct = sitk.GetImageFromArray(np.where(body | pedicle, 450, -50).astype(np.int16))
    ct.CopyInformation(mask)
    analyzer = PedicleAnalyzer(mask)
    analysis = analyzer.analyze_pedicle(analyzer.get_available_vertebrae()[0])
    analysis.left_pedicle_center = np.array([32.0, 48.0, 20.0])
    analysis.left_pedicle_axis = np.array([0.0, 1.0, 0.0])
    analysis.left_pedicle_width = 9.0
    analysis.success = True
    return ct, mask, analysis


def test_l5_body_target_uses_local_voxel_faces_for_each_ray():
    from src.core.trajectory_optimizer import l5_length_target

    ct, mask, analysis = _l5_length_phantom()
    measure = l5_length_target(ScrewGrader(mask, ct), analysis.vertebral_body_center)
    direction = np.array([0.0, -1.0, 0.0])
    assert measure is not None
    assert measure(np.array([20.0, 55.0, 20.0]), direction) == pytest.approx(12 + 0.8 * (49 - 12))
    assert measure(np.array([44.0, 55.0, 20.0]), direction) == pytest.approx(18 + 0.8 * (49 - 18))
    assert measure(np.array([5.0, 55.0, 20.0]), direction) is None


@pytest.mark.parametrize(("margin", "body_available", "expected"), [
    (2.0, True, 45.0),
    (8.0, True, 40.0),
    (2.0, False, 47.5),
])
def test_optimizer_selects_l5_catalogue_length_on_each_ray(
    monkeypatch, margin, body_available, expected,
):
    from src.core import trajectory_optimizer

    ct, mask, analysis = _l5_length_phantom()
    if not body_available:
        analysis.vertebral_body_center = None
    lengths = np.array([35.0, 40.0, 45.0, 47.5])
    entries = np.tile([32.0, 54.99, 20.0], (len(lengths), 1))
    targets = entries - lengths[:, None] * np.array([0.0, 1.0, 0.0])
    monkeypatch.setattr(trajectory_optimizer, "generate_candidates",
                        lambda *args, **kwargs: (entries, targets, lengths))
    config = PlannerConfig(anterior_margin_mm=margin, implant_lengths_mm=tuple(lengths))
    ranked = optimize_screw(ScrewGrader(mask, ct), analysis, "left", config)

    assert [candidate.length for candidate in ranked] == [expected]


def test_l5_length_tie_chooses_shorter_catalogue_size():
    from src.core.trajectory_optimizer import keep_longest_per_trajectory

    candidates = [_construct_candidate([32.0, 55.0, 20.0], 0.0, score)
                  for score in (0.8, 1.0)]
    for candidate, length in zip(candidates, (40.0, 45.0), strict=True):
        candidate.length = length
        candidate.target = candidate.entry - np.array([0.0, length, 0.0])

    selected = keep_longest_per_trajectory(candidates, target_length=lambda *_: 42.5)
    assert [candidate.length for candidate in selected] == [40.0]


@pytest.mark.parametrize(("label", "maximum", "angles", "expected"), [
    (26, 45.0, [-3.7, 19.9, 20.0, 35.0, 35.1, 40.0], [20.0, 35.0]),
    (27, 35.0, [-3.7, 14.9, 15.0, 35.0, 35.1], [15.0, 35.0]),
    (26, 45.0, [-3.7, 19.9, 35.1], [19.9]),
    (27, 10.0, [-3.7, 10.0, 15.0], [10.0]),
    (28, 45.0, [-3.7, 10.0, 45.0], [10.0, 45.0]),
    (32, 45.0, [-3.7, 10.0, 45.0], [-3.7, 10.0, 45.0]),
])
def test_l5_and_s1_convergence_only_filters_an_existing_pool(label, maximum, angles, expected):
    _, _, analysis = _setup()
    analysis.vertebra.label = label
    entries = np.tile([60.0, 58.0, 32.0], (len(angles), 1))
    radians = np.radians(angles)
    directions = np.column_stack([-np.sin(radians), -np.cos(radians), np.zeros(len(angles))])
    lengths = np.full(len(angles), 30.0)
    targets = entries + lengths[:, None] * directions
    batch = BatchResult(np.zeros(len(angles)), np.ones(len(angles)),
                        np.full(len(angles), 300.0), np.full(len(angles), 300.0))
    config = PlannerConfig(max_convergence_deg=maximum, endplate_parallel=False)
    ranked = score_candidates(batch, entries, targets, lengths, 5.0, analysis, "left",
                              config, OptimizerWeights())
    assert sorted(c.convergence_deg for c in ranked) == pytest.approx(expected)
    relaxed = label in (26, 27) and min(expected) < {26: 20.0, 27: 15.0}[label]
    assert all(
        any(w.startswith("Convergence window relaxed") for w in c.warnings) == relaxed
        for c in ranked
    )


def test_convergence_filter_uses_existing_endplate_pool():
    _, _, analysis = _setup()
    analysis.vertebra.label = 27
    analysis.upper_endplate_normal = np.array([0.0, 0.0, 1.0])
    entries = np.tile([60.0, 58.0, 32.0], (2, 1))
    targets = entries + np.array([[-7.0, -30.0, 0.0], [-12.0, -30.0, 12.0]])
    lengths = np.linalg.norm(targets - entries, axis=1)
    batch = BatchResult(np.zeros(2), np.ones(2), np.full(2, 300.0), np.full(2, 300.0))
    config = PlannerConfig(endplate_parallel=True, endplate_tolerance_deg=5.0)

    ranked = score_candidates(batch, entries, targets, lengths, 5.0, analysis, "left",
                              config, OptimizerWeights())
    assert len(ranked) == 1
    np.testing.assert_array_equal(ranked[0].target, targets[0])
    assert not any(w.startswith(ENDPLATE_BAND_RELAXED_PREFIX) for w in ranked[0].warnings)


def _scripted_lumbosacral_setup(label):
    """A slab that contains the scripted rays under the real single grade."""
    _, _, analysis = _setup()
    analysis.vertebra.label = label
    bone = np.zeros((64, 76, 76), dtype=np.uint8)
    bone[12:55, 9:62, 20:72] = label
    mask = sitk.GetImageFromArray(bone)
    ct = sitk.GetImageFromArray(np.where(bone, 300, -50).astype(np.int16))
    return ScrewGrader(mask, ct), analysis


@pytest.mark.parametrize(("default_facet", "default_angle", "wide_facet", "winner"), [
    (2, 25.0, 0, "wide"),
    (0, 5.1, 0, "wide"),
    (3, 25.0, 2, "wide"),
    (0, 5.1, 2, "default"),
    (0, 25.0, 0, "skip"),
])
def test_normal_width_searches_wide_grid_before_fallback(
    monkeypatch, default_facet, default_angle, wide_facet, winner,
):
    from src.core import trajectory_optimizer

    grader, analysis = _scripted_lumbosacral_setup(26)
    default_grid = trajectory_optimizer.DEFAULT_ENTRY_GRID_MM
    wide_grid = trajectory_optimizer.NARROW_ENTRY_GRID_MM
    grids = []

    def generate(*args, entry_grid_mm, **kwargs):
        grids.append(entry_grid_mm)
        default = entry_grid_mm == default_grid
        angle = np.radians(default_angle if default else 25.0)
        entries = np.array([[60.0 if default else 59.0, 58.0, 32.0]])
        targets = entries + 30.0 * np.array([[-np.sin(angle), -np.cos(angle), 0.0]])
        return entries, targets, np.array([30.0])

    monkeypatch.setattr(trajectory_optimizer, "generate_candidates", generate)
    monkeypatch.setattr(
        trajectory_optimizer, "facet_violation_grades_batch",
        lambda _, entries, *a: np.where(entries[:, 0] == 60.0, default_facet, wide_facet),
    )
    config = PlannerConfig(endplate_parallel=False, implant_diameters_mm=(4.0,),
                           implant_lengths_mm=(30.0,))

    best = optimize_screw(grader, analysis, "left", config)[0]

    if winner == "skip":
        assert grids == [default_grid]
    else:
        assert grids == [default_grid] * 3 + [wide_grid] * (1 if wide_facet <= 1 else 3)
    assert best.entry[0] == (59.0 if winner == "wide" else 60.0)
    assert best.facet_grade == (wide_facet if winner == "wide" else default_facet)
    assert best.breach_mm == 0.0
    assert best.convergence_deg == pytest.approx(5.1 if winner == "default" else 25.0)
    assert any("Convergence window relaxed" in warning for warning in best.warnings) == (
        winner == "default"
    )


@pytest.mark.parametrize("contained_diverging", [True, False])
def test_divergence_reason_requires_an_otherwise_feasible_ray(monkeypatch, contained_diverging):
    from src.core import trajectory_optimizer

    grader, analysis = _scripted_lumbosacral_setup(26)
    entries = np.array([[60.0 if contained_diverging else 70.0, 57.0, 32.0],
                        [24.0, 57.0, 32.0]])
    angles = np.radians([-3.0 if contained_diverging else -12.0, 25.0])
    lengths = np.full(2, 30.0)
    targets = entries + lengths[:, None] * np.column_stack(
        [-np.sin(angles), -np.cos(angles), np.zeros(2)]
    )
    grades = [grader.grade(entry, target, 4.0, 26, side="left", entry_zone_mm=ENTRY_ZONE_MM)
              for entry, target in zip(entries, targets, strict=True)]
    assert (grades[0].grade == "A") == contained_diverging
    assert grades[1].grade != "A"
    monkeypatch.setattr(trajectory_optimizer, "generate_candidates", lambda *a, **kw: (
        entries, targets, lengths,
    ))
    monkeypatch.setattr(trajectory_optimizer, "anterior_margin_clear", lambda *_: np.ones(2, bool))
    config = PlannerConfig(endplate_parallel=False, implant_diameters_mm=(4.0,),
                           implant_lengths_mm=(30.0,))
    rejections = set()

    assert optimize_screw(grader, analysis, "left", config, rejections=rejections) == []
    assert ("no converging trajectory found" in rejections) == contained_diverging


def test_optimizer_defers_convergence_relaxation_across_diameters(monkeypatch):
    from src.core import trajectory_optimizer

    grader, analysis = _scripted_lumbosacral_setup(27)
    batch = BatchResult(np.zeros(1), np.ones(1), np.full(1, 300.0), np.full(1, 300.0))
    tried = []

    def generate(*args, corridor_radius_mm, **kwargs):
        diameter = corridor_radius_mm * 2
        tried.append(diameter)
        angle = np.radians(13.5 if len(tried) == 1 else 20.0)
        entries = np.array([[60.0, 58.0, 32.0]])
        targets = entries + 30.0 * np.array([[-np.sin(angle), -np.cos(angle), 0.0]])
        return entries, targets, np.array([30.0])

    monkeypatch.setattr(trajectory_optimizer, "generate_candidates", generate)
    monkeypatch.setattr(trajectory_optimizer, "anterior_margin_clear", lambda *_: np.ones(1, bool))
    monkeypatch.setattr(grader, "evaluate_batch", lambda *args, **kwargs: batch)
    candidates = optimize_screw(grader, analysis, "left", PlannerConfig(endplate_parallel=False))

    assert tried == [5.5, 5.0]
    assert candidates[0].convergence_deg == pytest.approx(20.0)
    assert not any("Convergence window relaxed" in w for w in candidates[0].warnings)


def test_l5_body_target_uses_half_up_indices_on_anisotropic_grid():
    from src.core.trajectory_optimizer import l5_length_target

    bone = np.zeros((30, 55, 76), np.uint8)
    bone[5:20, 12:32, 15:60] = 27
    mask = sitk.GetImageFromArray(bone)
    mask.SetSpacing((0.75, 1.25, 1.5))
    mask.SetOrigin((3.25, -7.25, 11.0))
    body_center = np.array(mask.TransformContinuousIndexToPhysicalPoint((22.5, 22.0, 12.0)))
    start = np.array(mask.TransformContinuousIndexToPhysicalPoint((40.0, 44.0, 12.0)))

    measure = l5_length_target(ScrewGrader(mask), body_center)

    assert measure is not None
    assert measure(start, np.array([0.0, -1.0, 0.0])) == pytest.approx(35.625)


@pytest.mark.parametrize("sweep_angle", [22.5, 12.5, None])
def test_s1_optimizer_sweeps_about_body_before_skipping_divergence(monkeypatch, sweep_angle):
    from src.core import trajectory_optimizer

    grader, analysis = _scripted_lumbosacral_setup(26)
    batch = BatchResult(np.zeros(1), np.ones(1), np.full(1, 300.0), np.full(1, 300.0))
    stages = []

    def generate(*args, body_centered, body_convergence_window=None, **kwargs):
        stages.append((body_centered, body_convergence_window))
        use_angle = body_centered and sweep_angle is not None and (
            sweep_angle >= body_convergence_window[0]
        )
        angle = np.radians(sweep_angle if use_angle else -3.7)
        entries = np.array([[60.0, 58.0, 32.0]])
        targets = entries + 30.0 * np.array([[-np.sin(angle), -np.cos(angle), 0.0]])
        return entries, targets, np.array([30.0])

    monkeypatch.setattr(trajectory_optimizer, "generate_candidates", generate)
    monkeypatch.setattr(trajectory_optimizer, "anterior_margin_clear", lambda *_: np.ones(1, bool))
    monkeypatch.setattr(grader, "evaluate_batch", lambda *args, **kwargs: batch)
    rejections: set[str] = set()
    ranked = optimize_screw(grader, analysis, "left", PlannerConfig(), rejections=rejections)

    assert (False, None) in stages and (True, (20.0, 35.0)) in stages
    if sweep_angle != 22.5:
        assert (True, (0.0, 35.0)) in stages
    if sweep_angle is not None:
        assert [candidate.convergence_deg for candidate in ranked] == pytest.approx([sweep_angle])
        assert any("Convergence window relaxed" in w for w in ranked[0].warnings) == (
            sweep_angle < 20.0
        )
    else:
        assert ranked == []
        assert "no converging trajectory found" in rejections


def test_negative_convergence_cannot_set_the_endplate_pool():
    _, _, analysis = _setup()
    analysis.vertebra.label = 27
    analysis.upper_endplate_normal = np.array([0.0, 0.0, 1.0])
    entries = np.tile([60.0, 58.0, 32.0], (2, 1))
    targets = entries + np.array([[2.0, -30.0, 0.0], [-12.0, -30.0, 12.0]])
    lengths = np.linalg.norm(targets - entries, axis=1)
    batch = BatchResult(np.zeros(2), np.ones(2), np.full(2, 300.0), np.full(2, 300.0))

    ranked = score_candidates(
        batch, entries, targets, lengths, 5.0, analysis, "left",
        PlannerConfig(endplate_tolerance_deg=5.0), OptimizerWeights(),
    )

    assert [c.convergence_deg for c in ranked] == pytest.approx([21.80140949])
    assert endplate_band_relaxed_warning(5.0) in ranked[0].warnings


@pytest.mark.parametrize("first_facet_grade", [2, 3])
def test_optimizer_compares_facet_fallbacks_across_diameters(monkeypatch, first_facet_grade):
    from src.core import trajectory_optimizer

    grader, analysis = _scripted_lumbosacral_setup(27)
    batch = BatchResult(np.zeros(1), np.ones(1), np.full(1, 300.0), np.full(1, 300.0))
    tried = []

    def generate(*args, corridor_radius_mm, body_centered, body_convergence_window,
                 entry_grid_mm, **kwargs):
        diameter = corridor_radius_mm * 2
        tried.append((diameter, body_convergence_window, entry_grid_mm))
        if body_centered or diameter not in (5.5, 5.0):
            return np.empty((0, 3)), np.empty((0, 3)), np.empty(0)
        angle = np.radians(13.5 if diameter == 5.5 else 22.5)
        entries = np.array([[60.0, 58.0, 32.0]])
        targets = entries + 30.0 * np.array([[-np.sin(angle), -np.cos(angle), 0.0]])
        return entries, targets, np.array([30.0])

    def facets(_grader, entries, _targets, diameter, _label):
        return np.full(len(entries), first_facet_grade if diameter == 5.5 else 2)

    monkeypatch.setattr(trajectory_optimizer, "generate_candidates", generate)
    monkeypatch.setattr(trajectory_optimizer, "facet_violation_grades_batch", facets)
    monkeypatch.setattr(trajectory_optimizer, "anterior_margin_clear", lambda *_: np.ones(1, bool))
    monkeypatch.setattr(grader, "evaluate_batch", lambda *args, **kwargs: batch)
    candidates = optimize_screw(grader, analysis, "left", PlannerConfig(endplate_parallel=False))

    assert tried == [
        (d, window, grid)
        for grid in (trajectory_optimizer.DEFAULT_ENTRY_GRID_MM, trajectory_optimizer.NARROW_ENTRY_GRID_MM)
        for window in (None, (15.0, 35.0), (0.0, 35.0))
        for d in (5.5, 5.0, 4.5, 4.0)
    ]
    assert [(c.diameter, c.facet_grade) for c in candidates] == [(5.0, 2)]
    assert candidates[0].convergence_deg == pytest.approx(22.5)
    assert not any("Convergence window relaxed" in w for w in candidates[0].warnings)


def test_l5_body_target_spans_concavity_without_including_thick_pedicle():
    from src.core.trajectory_optimizer import l5_length_target

    bone = np.zeros((65, 100, 85), np.uint8)
    bone[12:52, 12:60, 12:70] = 27
    bone[12:52, 31:39, 12:40] = 0
    bone[23:40, 57:82, 18:35] = 27
    grader = ScrewGrader(sitk.GetImageFromArray(bone))
    isthmus = np.array([26., 72., 31.])
    measure = l5_length_target(grader, np.array([53., 30., 31.]), 17., isthmus=isthmus)

    assert measure is not None
    # Crossings are at 20 and 70 mm. The posterior 17 mm pedicle is excluded.
    assert measure(np.array([26., 81.5, 31.]), np.array([0., -1., 0.])) == pytest.approx(60.0, abs=1.0)


def test_optimizer_finds_a_real_body_sweep_ray_on_diverging_s1_axis():
    from tests.test_auto_screw_planner import _make_analysis

    bone = np.zeros((45, 80, 80), dtype=np.uint8)
    bone[8:38, 10:66, 8:72] = 26
    mask = sitk.GetImageFromArray(bone)
    ct = sitk.GetImageFromArray(np.where(bone, 450, -50).astype(np.int16))
    grader = ScrewGrader(mask, ct)
    angle = np.radians(75)
    analysis = _make_analysis(
        label=26, name="S1", left_center=np.array([46., 53., 20.]),
        left_axis=np.array([-np.sin(angle), np.cos(angle), 0.]),
        body_center=np.array([36., 36., 20.]),
    )
    config = PlannerConfig(max_convergence_deg=28.0, endplate_parallel=False,
                           implant_diameters_mm=(4.0,), implant_lengths_mm=(30.0,))
    heads, tips, _ = generate_candidates(grader, analysis, "left", config)
    assert len(heads)
    assert np.max(_trajectory_angles(tips - heads, "left")[0]) < 20.0

    ranked = optimize_screw(grader, analysis, "left", config)

    assert ranked
    assert all(20.0 - 1e-9 <= candidate.convergence_deg <= 28.0 + 1e-9 for candidate in ranked)
    assert not any("Convergence window relaxed" in w for c in ranked for w in c.warnings)
    assert all(candidate.breach_mm == 0.0 for candidate in ranked)


def test_facet_fallback_selects_lower_grade_before_the_endplate_band(monkeypatch):
    from src.core import trajectory_optimizer

    ct, mask, analysis = _setup()
    analysis.vertebra.label = 27
    analysis.upper_endplate_normal = np.array([0., 0., 1.])
    entries = np.tile([60., 58., 32.], (2, 1))
    targets = entries + np.array([[-12., -30., 12.], [-12., -30., 0.]])
    lengths = np.linalg.norm(targets - entries, axis=1)
    batch = BatchResult(np.zeros(2), np.ones(2), np.full(2, 300.), np.full(2, 300.))
    monkeypatch.setattr(
        trajectory_optimizer, "facet_violation_grades_batch", lambda *_: np.array([2, 3])
    )

    ranked = score_candidates(
        batch, entries, targets, lengths, 5.0, analysis, "left",
        PlannerConfig(endplate_tolerance_deg=5.0), OptimizerWeights(),
        grader=ScrewGrader(mask, ct), allow_facet_violation=True,
    )

    assert [c.facet_grade for c in ranked] == [2]
    assert ranked[0].convergence_deg == pytest.approx(21.80140949)
    assert endplate_band_relaxed_warning(5.0) in ranked[0].warnings


@pytest.mark.parametrize("narrow", [False, True])
@pytest.mark.parametrize("preferred_facets", [(0, 0), (2, 3)])
def test_single_grade_rejection_preserves_next_tier(monkeypatch, narrow, preferred_facets):
    from src.core import trajectory_optimizer

    bone = np.zeros((40, 70, 70), dtype=np.uint8)
    bone[5:35, 8:59, 8:62] = 26
    # This one-voxel notch is hit at the single-screw sampling phase only.
    bone[20, 31, 37] = 0
    bone[16:21, 42:46, 44:48] = 0
    mask = sitk.GetImageFromArray(bone)
    grader = ScrewGrader(mask)
    _, _, analysis = _setup()
    analysis.vertebra.label = 26
    analysis.vertebral_body_center = np.array([30., 30., 20.])
    analysis.upper_endplate_normal = np.array([0., 0., 1.])
    entries = np.array([[45., 58., 20.], [46., 58., 24.], [52., 58., 18.]])
    targets = entries + np.array([[-12., -30., 0.], [-12., -30., 7.], [-16., -40., 0.]])
    lengths = np.linalg.norm(targets - entries, axis=1)
    batch = grader.evaluate_batch(entries, targets, 4.0, 26, side="left", entry_zone_mm=ENTRY_ZONE_MM)
    single = grader.grade(entries[0], targets[0], 4.0, 26, side="left", entry_zone_mm=ENTRY_ZONE_MM)
    assert batch.breach_mm[0] == 0.0
    assert single.grade == "B"
    assert grader.grade(entries[1], targets[1], 4.0, 26, side="left", entry_zone_mm=ENTRY_ZONE_MM).grade == "A"

    monkeypatch.setattr(trajectory_optimizer, "generate_candidates", lambda *a, **kw: (
        entries, targets, lengths,
    ))
    monkeypatch.setattr(trajectory_optimizer, "facet_violation_grades_batch", lambda _, e, *a: (
        np.where(e[:, 0] == 45., preferred_facets[0], np.where(e[:, 0] == 46., preferred_facets[1], 3))
    ))
    config = PlannerConfig(implant_diameters_mm=(4.0,), endplate_tolerance_deg=5.0)
    candidates = optimize_screw(grader, analysis, "left", config, narrow=narrow)

    assert candidates
    assert candidates[0].entry == pytest.approx(entries[1])
    if preferred_facets == (0, 0):
        assert endplate_band_relaxed_warning(5.0) in candidates[0].warnings


def test_normal_width_retries_wider_grid_when_posterior_seed_misses():
    from tests.test_auto_screw_planner import _make_analysis

    z, y, x = np.ogrid[:90, :130, :130]
    x_mm, y_mm, z_mm = x * 0.5, y * 0.5, z * 0.5
    axis_x = 40 + np.tan(np.radians(20)) * (y_mm - 50)
    corridor = ((y_mm >= 6) & (y_mm <= 53)
                & ((x_mm - axis_x)**2 + (z_mm - 20)**2 <= 3.1**2))
    mask = sitk.GetImageFromArray(np.where(corridor, 27, 0).astype(np.uint8))
    mask.SetSpacing((0.5, 0.5, 0.5))
    analysis = _make_analysis(left_center=np.array([43.6, 50., 20.]),
                              left_width=5.2, body_center=np.array([25., 25., 20.]))
    grader = ScrewGrader(mask)
    config = PlannerConfig(endplate_parallel=False, implant_diameters_mm=(4.0,),
                           implant_lengths_mm=(35.0,))
    planner = make_planner(grader, config)
    assert planner._find_entry_point(analysis.left_pedicle_center, analysis.left_pedicle_axis, 27) is None
    assert not planner._is_narrow_side(analysis, "left")

    ranked = optimize_screw(grader, analysis, "left", config, planner=planner)

    assert ranked
    assert ranked[0].breach_mm == 0.0


@pytest.mark.parametrize("mode", ["legacy", "optimizer"])
def test_smaller_grade_a_beats_larger_lateral_breach(mode):
    from src.core.auto_screw_planner import AutoScrewPlanner

    ct, mask, analysis = _stepped_narrow_setup()
    config = PlannerConfig(mode=mode, accepted_breach_grade="B",
                           implant_diameters_mm=(5.5, 4.0))
    screw, = AutoScrewPlanner(ct, mask, config=config).plan_all([analysis], sides="left")
    assert screw.gertzbein_grade == "A"
    assert screw.diameter_mm == 4.0


@pytest.mark.parametrize("mode", ["legacy", "optimizer"])
def test_narrow_body_wall_clearance_is_enforced(mode):
    from src.core.auto_screw_planner import AutoScrewPlanner
    from tests.test_auto_screw_planner import _make_analysis, _make_bone_cylinder

    ct, mask = _make_bone_cylinder()
    analysis = _make_analysis(left_width=4.5)
    config = PlannerConfig(mode=mode, wall_clearance_mm=2.5)
    screws = AutoScrewPlanner(ct, mask, config=config).plan_all([analysis], sides="left")

    assert all(screw.metrics["min_wall_mm"] >= config.wall_clearance_mm for screw in screws)


@pytest.mark.parametrize(("closer_angle", "closer_diameter", "other_diameter", "same_grid"), [
    (2.6, 4.5, 4.5, True),
    (2.6, 4.5, 4.5, False),
    (2.5, 5.5, 6.0, False),
])
def test_optimizer_ranks_relaxed_l5_by_window_distance(
    monkeypatch, closer_angle, closer_diameter, other_diameter, same_grid,
):
    from src.core import trajectory_optimizer

    grader, analysis = _scripted_lumbosacral_setup(27)
    analysis.left_pedicle_width = 8.5

    def generate(*args, corridor_radius_mm, entry_grid_mm, **kwargs):
        diameter = corridor_radius_mm * 2
        default = entry_grid_mm == trajectory_optimizer.DEFAULT_ENTRY_GRID_MM
        rays = []
        if default and diameter == closer_diameter:
            rays.append((closer_angle, 30.0))
        if default == same_grid and diameter == other_diameter:
            rays.append((0.0, 40.0))
        angles = np.radians([angle for angle, _ in rays])
        lengths = np.array([length for _, length in rays])
        entries = np.tile([60.0, 58.0, 32.0], (len(rays), 1))
        targets = entries + lengths[:, None] * np.column_stack(
            [-np.sin(angles), -np.cos(angles), np.zeros(len(rays))]
        )
        return entries, targets, lengths

    monkeypatch.setattr(trajectory_optimizer, "generate_candidates", generate)
    monkeypatch.setattr(
        trajectory_optimizer, "anterior_margin_clear",
        lambda _grader, targets, *_: np.ones(len(targets), bool),
    )
    config = PlannerConfig(
        endplate_parallel=False, implant_diameters_mm=tuple(sorted({closer_diameter, other_diameter})),
        implant_lengths_mm=(30.0, 40.0),
    )

    best, = optimize_screw(grader, analysis, "left", config, top_k=1)

    assert best.breach_mm == 0.0
    assert best.convergence_deg == pytest.approx(closer_angle)
    assert best.diameter == closer_diameter
    assert any(w.startswith("Convergence window relaxed") for w in best.warnings)


def test_optimizer_ranks_close_relaxed_directions_after_catalogue_length_selection(monkeypatch):
    from src.core import trajectory_optimizer

    grader, analysis = _scripted_lumbosacral_setup(27)
    analysis.left_pedicle_width = 8.5
    angles = np.radians([7.500, 7.500, 7.501, 7.501])
    directions = np.column_stack([-np.sin(angles), -np.cos(angles), np.zeros(len(angles))])
    entries = np.tile([60.0, 58.0, 32.0], (len(angles), 1))
    lengths = np.array([30.0, 35.0, 30.0, 35.0])
    targets = entries + directions * lengths[:, None]

    def generate(*_args, **kwargs):
        diagnostics = kwargs.get("diagnostics")
        if diagnostics is not None:
            diagnostics["ray_directions"] = directions
        return entries, targets, lengths

    monkeypatch.setattr(trajectory_optimizer, "generate_candidates", generate)
    monkeypatch.setattr(trajectory_optimizer, "l5_length_target", lambda *a, **kw: lambda *_: 35.0)
    config = PlannerConfig(
        endplate_parallel=False, max_convergence_deg=7.501,
        implant_diameters_mm=(4.5,), implant_lengths_mm=(30.0, 35.0),
    )

    ranked = optimize_screw(grader, analysis, "left", config, top_k=0)

    assert [c.convergence_deg for c in ranked] == pytest.approx([7.501, 7.500])
    assert [c.length for c in ranked] == [35.0, 35.0]
    assert [c.breach_mm for c in ranked] == [0.0, 0.0]


@pytest.mark.parametrize(("label", "name", "axis_angle", "max_angle"), [
    (27, "L5", 8.0, 14.0),
    (26, "S1", 8.0, 19.0),
])
def test_side_grade_cache_preserves_plans_and_reduces_grading_work(
    monkeypatch, label, name, axis_angle, max_angle,
):
    from contextlib import nullcontext
    from dataclasses import asdict
    from unittest.mock import Mock

    from src.core.auto_screw_planner import AutoScrewPlanner
    from tests.test_auto_screw_planner import _make_analysis

    bone = np.zeros((45, 80, 80), dtype=np.uint8)
    bone[8:38, 10:66, 8:72] = label
    mask = sitk.GetImageFromArray(bone)
    ct = sitk.GetImageFromArray(np.where(bone, 450, -50).astype(np.int16))
    angle = np.radians(axis_angle)
    analysis = _make_analysis(
        label=label, name=name, left_center=np.array([46., 53., 20.]),
        left_axis=np.array([np.sin(angle), np.cos(angle), 0.]),
        body_center=np.array([36., 36., 20.]),
    )
    config = PlannerConfig(
        max_convergence_deg=max_angle, endplate_parallel=False,
        implant_diameters_mm=(4.0,), implant_lengths_mm=(25.0, 30.0),
    )
    grader = ScrewGrader(mask, ct)
    planner = AutoScrewPlanner(ct, mask, grader=grader, config=config)
    batch = Mock(wraps=grader._evaluate_slice)
    cylinder = Mock(wraps=grader.cylinder_points)
    monkeypatch.setattr(grader, "_evaluate_slice", batch)
    monkeypatch.setattr(grader, "cylinder_points", cylinder)

    def run():
        batch.reset_mock()
        cylinder.reset_mock()
        plans = planner.plan_all([analysis], sides="left")
        assert len(plans) == 1
        plan = asdict(plans[0])
        for field in ("entry_lps", "target_lps"):
            plan[field] = plan[field].tolist()
        assert any(w.startswith("Convergence window relaxed") for w in plan["warnings"])
        return plan, sum(len(call.args[0]) for call in batch.call_args_list), cylinder.call_count

    cached, cached_rows, cached_singles = run()
    monkeypatch.setattr(grader, "cache_grades", nullcontext)
    uncached, uncached_rows, uncached_singles = run()

    assert cached == uncached
    assert 0 < cached_rows < uncached_rows
    assert 0 < cached_singles < uncached_singles


def test_s1_windows_cap_configured_maximum_above_35_degrees():
    from src.core.trajectory_optimizer import (
        level_convergence_window,
        nonnegative_convergence_window,
    )

    config = PlannerConfig(min_convergence_deg=-5.0, max_convergence_deg=45.0)
    assert level_convergence_window(26, config) == (20.0, 35.0)
    assert nonnegative_convergence_window(config, label=26) == (0.0, 35.0)
    assert nonnegative_convergence_window(config, label=27) == (0.0, 45.0)
