"""scripts/compare_planning_defaults.py: previous-vs-current planning defaults."""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import compare_planning_defaults as cpd  # noqa: E402

from tests.test_auto_screw_planner import _make_analysis, _make_bone_cylinder  # noqa: E402
from tests.test_trajectory_optimizer import _narrow_setup  # noqa: E402


def _uncontained_narrow():
    """A narrow left side that only fits under the lateral Grade B policy."""
    ct, mask, analysis = _narrow_setup()
    assert analysis.left_pedicle_width < cpd.CURRENT_CONFIG.narrow_pedicle_mm
    analysis.width_flags.pop("left", None)
    analysis.right_pedicle_center = None
    return ct, mask, analysis


def test_configs_are_the_documented_pair():
    assert cpd.PREVIOUS_CONFIG.accepted_breach_grade == "B"
    assert cpd.PREVIOUS_CONFIG.place_uncontained_narrow is True
    assert cpd.CURRENT_CONFIG == cpd.PlannerConfig()


def test_previous_uncontained_narrow_screw_is_now_skipped():
    ct, mask, analysis = _uncontained_narrow()

    rows = cpd.compare_defaults(ct, mask, [analysis])

    left = next(r for r in rows if r.side == "left")
    assert left.level == "L4"
    assert left.previous.screw is not None
    assert left.previous.screw.gertzbein_grade == "B"
    assert left.previous.screw.metrics["medial_breach_mm"] == 0.0
    assert left.previous.screw.metrics["lateral_breach_mm"] > 0.0
    assert left.current.screw is None
    assert "no contained trajectory" in left.current.reason
    assert left.change == "now skipped"


def test_a_contained_side_is_unchanged_and_row_structure():
    ct, mask = _make_bone_cylinder()

    rows = cpd.compare_defaults(ct, mask, [_make_analysis()])

    assert [(r.level, r.side) for r in rows] == [("L5", "left"), ("L5", "right")]
    assert {r.change for r in rows} == {"same"}
    assert all(r.previous.screw is not None and r.current.screw is not None for r in rows)


def test_levels_filter_and_report_leak_no_path(tmp_path):
    ct, mask, analysis = _uncontained_narrow()
    assert cpd.compare_defaults(ct, mask, [analysis], levels=["L1"]) == []

    lines = cpd.format_report(cpd.compare_defaults(ct, mask, [analysis], levels=["l4"]))

    text = "\n".join(lines)
    assert "now skipped" in text and "screws placed: previous" in text
    assert "newly skipped (1): narrow pedicle: no contained trajectory" in text
    assert str(tmp_path) not in text and str(ROOT) not in text


def test_cli_help():
    out = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "compare_planning_defaults.py"), "--help"],
        capture_output=True, text=True, cwd=ROOT,
    )
    assert out.returncode == 0
    assert "--levels" in out.stdout and "--csv" in out.stdout
