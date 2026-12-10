"""Render the paper's one-column 2048 ablation figure from the archived outcomes."""
import argparse
import csv
from pathlib import Path

import reportlab
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas


HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "experiments" / "final_ablation_20261210" / "metrics.csv"
GROUPS = (
    ("Frozen policy", (
        ("released", "Full model"),
        ("no_tuples", "Remove six-cell values"),
        ("no_row", "Remove row/column value"),
        ("no_gain", "Remove merge score"),
        ("no_goal", "Remove first-2048 bonus"),
        ("feature_sum", "Sum features directly"),
    )),
    ("Matched refit", (
        ("refit_full", "Full features"),
        ("refit_no_tuples", "Remove six-cell values"),
    )),
)


def draw(metrics_path=DATA, output=HERE / "ablation2048_final.pdf"):
    with metrics_path.open(encoding="utf-8-sig", newline="") as stream:
        metrics = {r["arm"]: r for r in csv.DictReader(stream)}
    fonts = Path(reportlab.__file__).parent / "fonts"
    for name, filename in (("VeraRegular", "Vera.ttf"), ("VeraBold", "VeraBd.ttf")):
        pdfmetrics.registerFont(TTFont(name, str(fonts / filename)))
    colors = {key: HexColor(value) for key, value in {
        "ink": "#1e272d", "blue": "#195f85", "grid": "#d9dfe2", "axis": "#7b898e"
    }.items()}
    output.parent.mkdir(parents=True, exist_ok=True)
    pdf = Canvas(str(output), pagesize=(252, 154), invariant=1)
    pdf.setTitle("2048 ablations on 200 matched seeds")

    def text(x, y, value, size, *, bold=False, right=False, center=False):
        pdf.setFont("VeraBold" if bold else "VeraRegular", size)
        pdf.setFillColor(colors["ink"])
        draw_text = pdf.drawRightString if right else pdf.drawCentredString if center else pdf.drawString
        draw_text(x, y, value)

    def line(x0, y0, x1, y1, color, width):
        pdf.setStrokeColor(color)
        pdf.setLineWidth(width)
        pdf.line(x0, y0, x1, y1)

    left, right = 111, 205

    def x(value):
        return left + (right - left) * float(value) / 100

    for tick in (0, 25, 50, 75, 100):
        line(x(tick), 22, x(tick), 141, colors["grid"], .4)
        text(x(tick), 13.7, str(tick), 6.9, center=True)
    line(left, 22, right, 22, colors["axis"], .6)
    text((left + right) / 2, 2, "Games reaching 2048 (%)", 7.4, center=True)
    text(251, 146, "Successes", 7, bold=True, right=True)
    y = 146
    for heading, rows in GROUPS:
        text(1, y, heading, 8, bold=True)
        y -= 12
        for name, label in rows:
            row = metrics[name]
            hits, games = int(row["reached_2048"]), int(row["games"])
            rate = float(row["rate_pct"])
            if games != 200 or abs(100 * hits / games - rate) > 1e-8:
                raise ValueError(f"Unexpected successes or sample size for {name}")
            full = name in {"released", "refit_full"}
            color = colors["blue"] if full else colors["ink"]
            text(3.5, y-2.6, label, 7.4, bold=full)
            lo, hi = x(row["ci95_low_pct"]), x(row["ci95_high_pct"])
            line(lo, y, hi, y, color, 1.0)
            for bound in (lo, hi):
                line(bound, y-2.1, bound, y+2.1, color, .75)
            pdf.setFillColor(color)
            pdf.circle(x(rate), y, 1.7, stroke=0, fill=1)
            text(251, y-2.6, f"{hits}/{games}", 7.3, right=True, bold=full)
            y -= 11.6
        y -= 4.0
    pdf.showPage()
    pdf.save()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", type=Path, default=DATA)
    parser.add_argument("--out", type=Path, default=HERE / "ablation2048_final.pdf")
    args = parser.parse_args()
    draw(args.metrics, args.out)
