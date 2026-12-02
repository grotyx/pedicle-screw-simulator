"""Tabular screw plan list with theme-coloured Gertzbein grade chips."""

from copy import deepcopy
from typing import Optional

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QColor
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QHeaderView,
    QTableWidget,
    QTableWidgetItem,
)

from ..core.auto_screw_planner import NARROW_PEDICLE_WARNING_PREFIX
from ..utils.screw_metrics import (
    is_narrow_pedicle,
    pedicle_cell_text,
    screw_metrics,
)
from .styles import DEFAULT_THEME, get_theme

#: The always-shown status line of a screw with no breach: displayed, but not
#: itself something to worry about, so it is never counted.
NO_BREACH_LINE = "No estimated breach — CT review is still required."

#: Warning categories, most severe first.
WARNING_CATEGORIES = ("safety", "image", "info")

#: Display heading per category.
WARNING_CATEGORY_TITLES = {"safety": "Safety", "image": "Image", "info": "Info"}

#: Ordered keyword table for :func:`classify_warning`: the first row with a
#: keyword in the (lower-cased) text wins, and text matching no row is
#: "info". Built from the real warning strings in ``src.core`` and
#: ``src.tools.screw_tool``; ``tests/test_screw_plan_table.py`` runs every one
#: of them through here, so reword a warning and that test says which bucket
#: it fell into.
_WARNING_KEYWORDS = (
    # The "no breach" status line contains "estimated breach": rule it out first.
    ("info", ("no estimated breach",)),
    # A possible injury, or a screw placed against the planner's own rules.
    (
        "safety",
        (
            "estimated breach",
            "breach distance",
            "medial breach",
            "narrow pedicle",
            "not contained",
            "facet violation",
            "convergence window relaxed",
            "cortical clearance",
        ),
    ),
    # The image or its geometry cannot be trusted, or grading never ran.
    (
        "image",
        (
            "width uncertain",
            "endplate",
            "pca axis",
            "not graded",
            "grade n/a",
            "gantry tilt",
            "slice spacing",
        ),
    ),
)


def classify_warning(text: str) -> str:
    """Bucket one warning line: ``"safety"``, ``"image"`` or ``"info"``."""
    lowered = str(text).lower()
    for category, keywords in _WARNING_KEYWORDS:
        if any(keyword in lowered for keyword in keywords):
            return category
    return "info"


def screw_warning_lines(screw) -> list[str]:
    """Full, human-readable warning text for one screw, most-relevant first.

    This always leads with a grade/breach status line -- "Grade N/A", "an
    estimated breach", or "no estimated breach" -- ahead of the planner/
    grader's own ``warnings`` list, with any narrow-pedicle note moved to the
    very front since it explains why the screw is the size it is. The Review
    step's warning card and the plan table's per-row tooltip both build their
    text from this one function, so they can never disagree about what a
    screw's warnings are.
    """
    if getattr(screw, "grading_pending", False):
        return ["grading after release"]
    breach_distance = float(getattr(screw, "breach_distance", 0.0) or 0.0)
    grade = str(getattr(screw, "grade", "") or "")
    lines = list(getattr(screw, "warnings", []) or [])
    if grade == "N/A":
        lines.insert(0, "Grade N/A — run segmentation to grade this screw.")
    elif breach_distance > 0.0:
        lines.insert(
            0, f"Estimated breach {breach_distance:.1f} mm — verify on CT."
        )
    else:
        lines.insert(0, NO_BREACH_LINE)
    lines.sort(key=lambda line: not line.startswith(NARROW_PEDICLE_WARNING_PREFIX))
    return lines


def screw_warning_counts(screw) -> dict[str, int]:
    """How many things about this screw are worth a second look, per category.

    Counts every line :func:`screw_warning_lines` shows except the "no
    estimated breach" status line, so the plan table's per-row chip and the
    expanded text agree on what "N warnings" means.
    """
    counts = dict.fromkeys(WARNING_CATEGORIES, 0)
    for line in screw_warning_lines(screw):
        if line != NO_BREACH_LINE:
            counts[classify_warning(line)] += 1
    return counts


def screw_warning_count(screw) -> int:
    """Total of :func:`screw_warning_counts`."""
    return sum(screw_warning_counts(screw).values())


def worst_warning_category(counts) -> Optional[str]:
    """The most severe category with a non-zero count, or None at zero."""
    return next((c for c in WARNING_CATEGORIES if counts.get(c, 0) > 0), None)


def grouped_warning_text(lines) -> str:
    """Lines grouped under category headings, most severe first (no empty groups)."""
    groups = {category: [] for category in WARNING_CATEGORIES}
    for line in lines:
        groups[classify_warning(line)].append(line)
    out: list[str] = []
    for category in WARNING_CATEGORIES:
        if groups[category]:
            out.append(WARNING_CATEGORY_TITLES[category])
            out.extend(f"• {line}" for line in groups[category])
    return "\n".join(out)


#: Column headers, in display order. Kept short so they survive the default
#: control-panel width; the units live in COLUMN_TOOLTIPS instead. Source
#: (auto/manual) moved to the Review step's Details section and the CSV
#: export -- at a glance, whether a screw has warnings matters more than
#: how it was placed (Surgimap and Stryker's planners both lead with a
#: QA-at-a-glance column rather than provenance).
COLUMN_TITLES = (
    "#",
    "Level",
    "Side",
    "Ped.",
    "Ø",
    "Len",
    "Grade",
    "⚠",
)

#: Header tooltips, in display order -- this is where the units went.
COLUMN_TOOLTIPS = (
    "Screw number",
    "Vertebral level",
    "Side (left / right)",
    "Measured pedicle width (mm)",
    "Screw diameter (mm)",
    "Screw length (mm)",
    "Gertzbein-Robbins breach grade",
    "Number of warnings, coloured by the worst kind (red safety, amber image, grey info) — the Review step lists them",
)

#: Index of the column that carries the coloured narrow-pedicle chip.
PEDICLE_COLUMN = 3

#: Index of the column that carries the coloured grade chip.
GRADE_COLUMN = 6

#: Warning category -> palette token for the count chip. Info is the same muted
#: grey the "Grade N/A" chip uses.
WARNING_CHIP_TOKENS = {"safety": "danger", "image": "warning", "info": "grade_na"}

#: Index of the column that carries the per-row warning count chip.
WARNINGS_COLUMN = 7

#: Columns sized to their content: the number, the three
#: measurements and the two chips, none of which may elide.
_FIT_COLUMNS = (0, PEDICLE_COLUMN, 4, 5, GRADE_COLUMN, WARNINGS_COLUMN)

#: Columns that absorb the leftover width.
_STRETCH_COLUMNS = (1, 2)

#: Floor under every column. Qt applies one minimum to the whole header, so
#: this stays modest -- the grade chip gets its full width from
#: ResizeToContents and only leans on this floor in a very narrow panel.
MINIMUM_SECTION_WIDTH_PX = 32

#: Columns whose numeric content reads better right-aligned.
_NUMERIC_COLUMNS = (0, 4, 5)

#: Gertzbein grade -> palette token. D and E share the danger colour; anything
#: else (including "N/A" before segmentation has run) falls back to grey.
GRADE_TOKENS = {
    "A": "grade_a",
    "B": "grade_b",
    "C": "grade_c",
    "D": "grade_d",
    "E": "grade_d",
}


def screw_row_cells(index: int, screw) -> tuple[str, ...]:
    """Return the eight display strings for one screw, in column order.

    Source (auto/manual) is not one of them any more -- it moved to the
    Review step's Details section and stays in the CSV export -- so this
    row's last cell is the warning count instead (blank at zero).
    """
    level = getattr(screw, "vertebra_level", None) or "Manual"
    side_value = getattr(screw, "side", None)
    # One letter: the column is narrow and "Left"/"Right" elided to "L…".
    side = {"left": "L", "right": "R"}.get(str(side_value or "").lower(), "--")
    warning_count = screw_warning_count(screw)
    return (
        f"{index + 1} ✓" if getattr(screw, "reviewed", False) else str(index + 1),
        str(level),
        side,
        "--" if getattr(screw, "grading_pending", False) else pedicle_cell_text(screw_metrics(screw)),
        f"{float(screw.diameter):.1f}",
        f"{float(screw.length):.1f}",
        "grading after release" if getattr(screw, "grading_pending", False) else f"Grade {screw.grade}",
        str(warning_count) if warning_count > 0 else "",
    )


class ScrewPlanTable(QTableWidget):
    """A drop-in replacement for the old multi-line screw ``QListWidget``.

    ``currentRowChanged(int)`` mirrors ``QListWidget``'s signal of the same
    name (including the ``-1`` emitted when the selection is cleared) so the
    three controllers that listen to it keep working unchanged.
    """

    currentRowChanged = pyqtSignal(int)
    screwsChanged = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(0, len(COLUMN_TITLES), parent)
        self.setObjectName("screwPlanTable")
        self.setHorizontalHeaderLabels(list(COLUMN_TITLES))
        self.verticalHeader().setVisible(False)
        self.setSelectionBehavior(
            QAbstractItemView.SelectionBehavior.SelectRows
        )
        self.setSelectionMode(
            QAbstractItemView.SelectionMode.SingleSelection
        )
        self.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.setAlternatingRowColors(True)
        self.setShowGrid(False)
        self.setWordWrap(False)
        self.setVerticalScrollMode(
            QAbstractItemView.ScrollMode.ScrollPerPixel
        )
        self.setVerticalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOn
        )
        self.setMinimumHeight(160)
        # No maximum any more: the Review step is built around this table,
        # which should absorb whatever vertical room the panel can give it
        # rather than being capped and squeezed to a few visible rows.
        self.setMaximumHeight(16777215)

        for column, tooltip in enumerate(COLUMN_TOOLTIPS):
            header_item = self.horizontalHeaderItem(column)
            if header_item is not None:
                header_item.setToolTip(tooltip)

        header = self.horizontalHeader()
        header.setMinimumSectionSize(MINIMUM_SECTION_WIDTH_PX)
        for column in _STRETCH_COLUMNS:
            header.setSectionResizeMode(column, QHeaderView.ResizeMode.Stretch)
        for column in _FIT_COLUMNS:
            header.setSectionResizeMode(
                column, QHeaderView.ResizeMode.ResizeToContents
            )

        self._theme_name = DEFAULT_THEME
        self._last_row = -1
        self.currentCellChanged.connect(self._on_current_cell_changed)

    # -- QListWidget-compatible surface ------------------------------------

    def count(self) -> int:
        """Number of screw rows (``QListWidget.count`` equivalent)."""
        return self.rowCount()

    def clear(self) -> None:
        """Drop every row but keep the header labels."""
        self.clearContents()
        self.setRowCount(0)
        self._sync_current_row()

    def setCurrentRow(self, row: int) -> None:
        """Select one row, or clear the selection for an out-of-range index."""
        if row is None or int(row) < 0 or int(row) >= self.rowCount():
            self.setCurrentCell(-1, -1)
        else:
            self.setCurrentCell(int(row), 0)

    # -- Screw-specific API ------------------------------------------------

    def addScrewRow(self, screw, index: Optional[int] = None) -> int:
        """Append one screw and return the row it landed on."""
        row = self.rowCount()
        self.insertRow(row)
        self._fill_row(row, row if index is None else int(index), screw)
        return row

    def updateScrewRow(self, index: int, screw) -> None:
        """Re-render one existing row after its screw changed."""
        row = int(index)
        if 0 <= row < self.rowCount():
            self._fill_row(row, row, screw)

    def rowText(self, index: int) -> str:
        """Return one row's cells joined with ' · ', or '' when out of range."""
        row = int(index)
        if not 0 <= row < self.rowCount():
            return ""
        return " · ".join(
            (self.item(row, column).text() if self.item(row, column) else "")
            for column in range(self.columnCount())
        )

    def gradeColor(self, grade) -> str:
        """Return the palette colour this table paints for one grade."""
        token = GRADE_TOKENS.get(str(grade).strip().upper(), "grade_na")
        return get_theme(self._theme_name)[token]

    def scrollToRow(self, index: int) -> None:
        """Centre one row in the viewport, if it exists."""
        item = self.item(int(index), 0)
        if item is not None:
            self.scrollToItem(
                item,
                QAbstractItemView.ScrollHint.PositionAtCenter,
            )

    def apply_theme(self, theme_name: str) -> None:
        """Repaint every grade, narrow-pedicle, and warning chip after a palette change."""
        self._theme_name = str(theme_name)
        for row in range(self.rowCount()):
            chip = self.item(row, GRADE_COLUMN)
            if chip is not None:
                self._paint_grade_chip(row, self._grade_of_row(row))
                self._paint_pedicle_chip(row, self._narrow_of_row(row))
            warning_item = self.item(row, WARNINGS_COLUMN)
            if warning_item is not None:
                self._paint_warning_cell(row)

    # -- Internals ---------------------------------------------------------

    def _grade_of_row(self, row: int) -> str:
        chip = self.item(row, GRADE_COLUMN)
        if chip is None:
            return "N/A"
        return chip.text().removeprefix("Grade").strip() or "N/A"

    def _fill_row(self, row: int, index: int, screw) -> None:
        """Update retained cells and notify views once for the changed range."""
        roles = (
            Qt.ItemDataRole.DisplayRole, Qt.ItemDataRole.ToolTipRole,
            Qt.ItemDataRole.BackgroundRole, Qt.ItemDataRole.ForegroundRole,
            Qt.ItemDataRole.TextAlignmentRole, Qt.ItemDataRole.UserRole,
        )
        def values(column):
            item = self.item(row, column)
            return tuple(item.data(role) for role in roles) if item else None

        state_role = int(Qt.ItemDataRole.UserRole) + 1
        first = self.item(row, 0)
        previous = first.data(state_role) if first is not None else None
        state = deepcopy(vars(screw))
        before = [values(column) for column in range(self.columnCount())]
        model = self.model()
        blocked = model.blockSignals(True)
        try:
            self._update_row_items(row, index, screw)
            if previous != state:
                self.item(row, 0).setData(state_role, state)
        finally:
            model.blockSignals(blocked)
        changed = [column for column in range(self.columnCount()) if before[column] != values(column)]
        if changed and not blocked:
            model.dataChanged.emit(model.index(row, min(changed)), model.index(row, max(changed)), [])
        if previous is not None and previous != state:
            self.screwsChanged.emit()

    def _update_row_items(self, row: int, index: int, screw) -> None:
        for column, text in enumerate(screw_row_cells(index, screw)):
            item = self.item(row, column)
            if item is None:
                item = QTableWidgetItem()
                self.setItem(row, column, item)
            if item.text() != text:
                item.setText(text)
            item.setFlags(
                Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable
            )
            if column in _NUMERIC_COLUMNS:
                item.setTextAlignment(
                    Qt.AlignmentFlag.AlignRight
                    | Qt.AlignmentFlag.AlignVCenter
                )
            else:
                item.setTextAlignment(
                    Qt.AlignmentFlag.AlignLeft
                    | Qt.AlignmentFlag.AlignVCenter
                )
        self._paint_grade_chip(row, "NA" if getattr(screw, "grading_pending", False) else str(screw.grade))
        self._paint_pedicle_chip(row, not getattr(screw, "grading_pending", False) and is_narrow_pedicle(screw_metrics(screw)))
        item = self.item(row, WARNINGS_COLUMN)
        if item is not None:
            # The same lines the Review card shows, so a row counted only for
            # Grade N/A or a breach (no planner warnings at all) still gets a
            # tooltip that explains the count instead of "No warnings
            # recorded for this screw".
            item.setToolTip(grouped_warning_text(screw_warning_lines(screw)))
            item.setData(
                Qt.ItemDataRole.UserRole,
                worst_warning_category(screw_warning_counts(screw)),
            )
        self._paint_warning_cell(row)

    def _paint_warning_cell(self, row: int) -> None:
        """Chip the count in the colour of the worst warning category.

        The category is stashed on the item (like the narrow-pedicle flag) so
        :meth:`apply_theme` can repaint without the screw.
        """
        item = self.item(row, WARNINGS_COLUMN)
        if item is None:
            return
        category = item.data(Qt.ItemDataRole.UserRole)
        if category not in WARNING_CHIP_TOKENS or not item.text().strip():
            item.setData(Qt.ItemDataRole.BackgroundRole, None)
            item.setData(Qt.ItemDataRole.ForegroundRole, None)
            return
        palette = get_theme(self._theme_name)
        item.setBackground(QColor(palette[WARNING_CHIP_TOKENS[category]]))
        item.setForeground(QColor(palette["grade_text"]))
        item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)

    def _paint_pedicle_chip(self, row: int, narrow: bool) -> None:
        """Chip a narrow pedicle in the danger colour; leave the rest plain.

        The flag is stashed on the item so :meth:`apply_theme` can repaint the
        chip without the screw, exactly as the grade chip is repainted from its
        own text.
        """
        chip = self.item(row, PEDICLE_COLUMN)
        if chip is None:
            return
        chip.setData(Qt.ItemDataRole.UserRole, bool(narrow))
        if not narrow:
            chip.setData(Qt.ItemDataRole.BackgroundRole, None)
            chip.setData(Qt.ItemDataRole.ForegroundRole, None)
            chip.setTextAlignment(
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
            )
            return
        palette = get_theme(self._theme_name)
        chip.setBackground(QColor(palette["grade_d"]))
        chip.setForeground(QColor(palette["grade_text"]))
        chip.setTextAlignment(Qt.AlignmentFlag.AlignCenter)

    def _narrow_of_row(self, row: int) -> bool:
        chip = self.item(row, PEDICLE_COLUMN)
        return bool(chip is not None and chip.data(Qt.ItemDataRole.UserRole))

    def _paint_grade_chip(self, row: int, grade: str) -> None:
        chip = self.item(row, GRADE_COLUMN)
        if chip is None:
            return
        palette = get_theme(self._theme_name)
        token = GRADE_TOKENS.get(str(grade).strip().upper(), "grade_na")
        chip.setBackground(QColor(palette[token]))
        chip.setForeground(QColor(palette["grade_text"]))
        chip.setTextAlignment(Qt.AlignmentFlag.AlignCenter)

    def _on_current_cell_changed(self, *_args) -> None:
        self._sync_current_row()

    def _sync_current_row(self) -> None:
        row = self.currentRow()
        if row != self._last_row:
            self._last_row = row
            self.currentRowChanged.emit(row)
