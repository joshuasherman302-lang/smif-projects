"""Excel models with live formulas: blue is typed, black is worked out, and checks are built in."""

from __future__ import annotations

from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill
from openpyxl.utils import get_column_letter

BLUE, BLACK = Font(name="Arial", size=10, color="0000FF"), Font(name="Arial", size=10)
BOLD = Font(name="Arial", size=10, bold=True)
TITLE = Font(name="Arial", size=14, bold=True)
SHADE = PatternFill("solid", fgColor="FFF2CC")
HEAD = PatternFill("solid", fgColor="D9E1F2")


class Book:
    """A workbook that knows which cells must equal zero or be TRUE."""

    def __init__(self, title: str) -> None:
        self.wb = Workbook()
        self.wb.active.title = "Checks"
        self.checks: list[tuple[str, str]] = []
        self.title = title

    def sheet(self, name: str, heading: str, widths: tuple[int, ...] = (34,)) -> str:
        ws = self.wb.create_sheet(name)
        ws["A1"], ws["A1"].font = heading, TITLE
        ws.sheet_view.showGridLines = False
        for i, w in enumerate(widths, 1):
            ws.column_dimensions[get_column_letter(i)].width = w
        ws.freeze_panes = "B4"
        return name

    def put(self, sheet: str, cell: str, value: object, fmt: str = "General") -> str:
        """Write a value (blue) or a formula (black). Returns the address for other formulas."""
        c = self.wb[sheet][cell]
        c.value, c.number_format = value, fmt
        live = isinstance(value, str) and value.startswith("=")
        c.font = BLACK if live or isinstance(value, str) else BLUE
        if not live and not isinstance(value, str):
            c.fill = SHADE
        return f"{sheet}!{cell}"

    def row(self, sheet: str, r: int, label: str, values: list, fmt="#,##0.0", col: int = 2):
        """A label and its numbers. Returns the cell addresses, left to right."""
        self.wb[sheet].cell(r, 1, label).font = BLACK
        at = [f"{get_column_letter(col + i)}{r}" for i in range(len(values))]
        for a, v in zip(at, values, strict=True):
            self.put(sheet, a, v, fmt)
        return at

    def head(self, sheet: str, r: int, labels: list) -> None:
        for i, v in enumerate(labels, 1):
            c = self.wb[sheet].cell(r, i, v)
            c.font, c.fill = BOLD, HEAD

    def check(self, name: str, formula: str) -> None:
        """A formula that must be TRUE."""
        self.checks.append((name, formula))

    def save(self, path: Path) -> Path:
        ws = self.wb["Checks"]
        ws["A1"], ws["A1"].font = self.title, TITLE
        ws["A2"] = "Blue cells are typed in. Black cells are worked out. Every check must be TRUE."
        ws.column_dimensions["A"].width = 60
        self.head("Checks", 4, ["Check", "Result"])
        for i, (name, f) in enumerate(self.checks, 5):
            ws.cell(i, 1, name).font = BLACK
            ws.cell(i, 2, f).font = BLACK
        last = 4 + len(self.checks)
        ws["A3"], ws["B3"] = "Whole model", f'=IF(AND(B5:B{last}),"PASS","FAIL")'
        ws["A3"].font = ws["B3"].font = BOLD
        path.parent.mkdir(parents=True, exist_ok=True)
        self.wb.save(path)
        return path
