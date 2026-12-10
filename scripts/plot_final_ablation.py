"""Draw the paired 2048 ablation figures from the archived CSVs (ReportLab and PyMuPDF)."""
import argparse
import csv
from collections import Counter, defaultdict
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from statistics import mean

import pymupdf
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas


WIDTH, HEIGHT = 800, 526
INK, MUTED, GRID, RULE = "#182C38", "#4E6069", "#E1E7E9", "#AFBCC3"
BLUE, RUST = "#17638A", "#A74B26"
GROUPS = [
    ("最终模型与冻结特征消融", [
        ("released", "完整模型"), ("no_tuples", "移除六格组合价值"),
        ("no_row", "移除行列价值"), ("no_gain", "移除即时合并分"), ("no_goal", "移除首次达标奖励")]),
    ("动作评分与价值表", [
        ("feature_sum", "相同特征直接求和"), ("trained_td", "原生 TD · 已训练"),
        ("initial_td", "原生 TD · 初始化 ¹")]),
    ("同预算 GPU 重训", [("refit_full", "完整特征重训"), ("refit_no_tuples", "移除六格组合价值 ²")]),
    ("版本对照", [("previous", "旧部署模型")]),
]
SERIES = [
    ("released", "完整模型", BLUE, ()),
    ("feature_sum", "相同特征求和", "#AE562B", (5, 2.3)),
    ("no_row", "移除行列价值", "#6C5E86", (2.8, 2.0)),
    ("no_tuples", "移除六格组合价值", "#45565A", (6, 2, 1.3, 2)),
]


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def load_results(root):
    metrics = {r["arm"]: r for r in read_rows(root / "metrics.csv")}
    comparisons = {r["comparison_arm"]: r for r in read_rows(root / "contrasts.csv")}
    games = defaultdict(dict)
    for row in read_rows(root / "episodes.csv"):
        seed = int(row["seed"])
        if seed in games[row["arm"]]:
            raise ValueError("Duplicate seed within an arm")
        games[row["arm"]][seed] = row
    arms = {arm for _, rows in GROUPS for arm, _ in rows}
    if set(games) != arms or set(metrics) != arms or set(comparisons) != arms - {"released", "refit_full"}:
        raise ValueError("Inconsistent experiment arms")
    for arm, rows in games.items():
        if set(rows) != set(range(101000, 101200)):
            raise ValueError(f"Unexpected seed range for {arm}")
        r = metrics[arm]
        if (int(r["games"]) != len(rows) or int(r["reached_2048"]) != sum(x["reached_2048"] == "True" for x in rows.values())
                or mean(int(x["score"]) for x in rows.values()) != float(r["mean_score"])
                or mean(int(x["steps"]) for x in rows.values()) != float(r["mean_steps"])):
            raise ValueError(f"Game data and summary differ for {arm}")
    for arm, row in comparisons.items():
        reference = games[row["arm"]]
        difference = sum((reference[s]["reached_2048"] == "True") - (g["reached_2048"] == "True") for s, g in games[arm].items())
        if abs(100 * difference / len(reference) - float(row["diff_pp"])) > 1e-8:
            raise ValueError(f"Paired comparison mismatch for {arm}")
    return metrics, comparisons, games


class Page:
    """Physical coordinates in PDF points, measured from the upper-left corner."""
    def __init__(self, pdf):
        self.pdf = pdf

    def text(self, x, y, string, size=9, color=INK, bold=False, align="left"):
        c = self.pdf
        c.setFont("FigureBold" if bold else "Figure", size)
        c.setFillColor(HexColor(color))
        {"left": c.drawString, "right": c.drawRightString, "center": c.drawCentredString}[align](x, HEIGHT-y, string)

    def line(self, x1, y1, x2, y2, color=GRID, width=.55, dash=()):
        c = self.pdf
        c.setDash(dash)
        c.setStrokeColor(HexColor(color))
        c.setLineWidth(width)
        c.line(x1, HEIGHT-y1, x2, HEIGHT-y2)
        c.setDash([])

    def dot(self, x, y, color, radius=3.2):
        self.pdf.setFillColor(HexColor(color))
        self.pdf.circle(x, HEIGHT-y, radius, stroke=0, fill=1)

    def interval(self, scale, y, point, low, high, color):
        self.line(scale(low), y, scale(high), y, color, 1.25)
        for bound in [low, high]:
            self.line(scale(bound), y-2.5, scale(bound), y+2.5, color, .85)
        self.dot(scale(point), y, color)

    def header(self, title, description):
        self.text(24, 30, title, 20, bold=True)
        self.text(24, 51, description, 10, MUTED)
        self.line(24, 64, WIDTH-24, 64, RULE)


def scale_to(lo, hi, left, right):
    return lambda v: left + (v-lo) * (right-left) / (hi-lo)


def compact(v):
    return f"{float(v):.1f}".removesuffix(".0").replace("-", "−")


def ablation_figure(page, metrics, comparisons):
    page.header("2048 单步策略的组件消融", "11 组策略共用 200 个留出种子（101000–101199），每局最多 2,000 步。")
    page.text(24, 87, "A   各组达到 2048 的比例", 13, bold=True)
    page.text(461, 87, "B   参照模型的配对达标率优势", 13, bold=True)
    page.text(24, 104, "点为达标率，横线为 Wilson 95% 置信区间", 8.5, MUTED)
    page.text(461, 104, "差值为参照组减当前行，正值表示参照组达标率更高", 8.5, MUTED)
    ax = scale_to(0, 100, 178, 347)
    bx = scale_to(-8, 100, 480, 641)
    page.text(436, 124, "成功局数", 8.5, MUTED, align="right")
    page.text(775, 124, "差值 [95% 区间]", 8.5, MUTED, align="right")
    y = 124
    row_positions, sections = {}, []
    for group, rows in GROUPS:
        sections.append((group, y))
        for name, label in rows:
            y += 19
            row_positions[name] = (label, y)
        y += 22
    bottom = max(row for _, row in row_positions.values()) + 12
    for tick in (0, 25, 50, 75, 100):
        page.line(ax(tick), 132, ax(tick), bottom)
        page.text(ax(tick), bottom+13, str(tick), 8.3, MUTED, align="center")
    for tick in (0, 25, 50, 75, 100):
        page.line(bx(tick), 132, bx(tick), bottom, MUTED if tick==0 else GRID, .75 if tick==0 else .5)
        page.text(bx(tick), bottom+13, str(tick), 8.3, MUTED, align="center")
    page.line(ax(80), 132, ax(80), bottom, RUST, .85, (3, 2))
    page.text(ax(80), 125, "80% 目标", 8.2, RUST, align="center")
    for group, y in sections:
        page.text(24, y+2, group, 8.8, MUTED, bold=True)
    for arm, (label, y) in row_positions.items():
        r = metrics[arm]
        page.text(31, y+3, label, 10.1, bold=arm=="released")
        page.interval(ax, y, float(r["rate_pct"]), float(r["ci95_low_pct"]), float(r["ci95_high_pct"]), BLUE)
        page.text(382, y+3, compact(r["rate_pct"])+"%", 9.3, BLUE, bold=arm=="released", align="right")
        page.text(436, y+3, r["reached_2048"]+"/"+r["games"], 9.2, align="right")
        if arm in comparisons:
            contrast = comparisons[arm]
            d, low, high = (float(contrast[k]) for k in ("diff_pp","ci95_low_pp","ci95_high_pp"))
            page.interval(bx, y, d, low, high, INK)
            page.text(775, y+3, f"{compact(d)}  [{compact(low)}, {compact(high)}]", 9.4, align="right")
        else:
            page.text(775, y+3, "参照组", 8.7, MUTED, align="right")
    page.line(ax(0), bottom, ax(100), bottom, RULE)
    page.line(bx(-8), bottom, bx(100), bottom, RULE)
    page.text(ax(50), bottom+28, "达标率（%）", 9.5, align="center")
    page.text(bx(46), bottom+28, "达标率差值（百分点）", 9.5, align="center")
    page.line(24, 461, 776, 461, RULE)
    page.text(24, 479, "B 的默认参照为完整模型。¹ 对应已训练的原生 TD。² 对应完整特征重训。区间按游戏种子配对重采样 10,000 次。", 9, MUTED)
    page.text(24, 495, "首次达标奖励仅在推理时移除。该行的 200 对达标标志全部一致。相同特征直接求和为补充对照。", 9, MUTED)
    page.text(24, 511, "0/200 的 Wilson 95% 上限为 1.9%。区间按单项比较计算，同预算重训使用一个训练种子。", 8.5, MUTED)


def ecdf(page, games, field, frame, maximum, ticks, label):
    x0, y0, x1, y1 = frame
    sx = scale_to(0, maximum, x0, x1-5)
    sy = scale_to(0, 1, y1, y0)
    for tick in (0, .25, .5, .75, 1):
        page.line(x0, sy(tick), x1, sy(tick))
        page.text(x0-7, sy(tick)+3, str(round(100*tick)), 8.5, MUTED, align="right")
    for tick in ticks:
        page.line(sx(tick), y1, sx(tick), y1+3, RULE)
        page.text(sx(tick), y1+15, f"{tick:,}", 8.3, MUTED, align="center")
    page.line(x0, y0, x0, y1, RULE)
    page.line(x0, y1, x1, y1, RULE)
    for arm, _, color, dash in reversed(SERIES):
        values = Counter(int(r[field]) for r in games[arm].values())
        n = len(games[arm])
        count = 0
        c = page.pdf
        path = c.beginPath()
        path.moveTo(x0, HEIGHT-y1)
        for value, frequency in sorted(values.items()):
            path.lineTo(sx(value), HEIGHT-sy(count/n))
            count += frequency
            path.lineTo(sx(value), HEIGHT-sy(count/n))
        path.lineTo(x1, HEIGHT-sy(1))
        c.setStrokeColor(HexColor(color))
        c.setDash(dash)
        c.setLineWidth(1.35)
        c.drawPath(path, stroke=1)
        c.setDash([])
    page.text((x0+x1)/2, y1+33, label, 10, align="center")


def distributions(page, metrics, games):
    page.header("主要消融组的逐局得分与步数分布", "每条曲线包含 200 局。纵轴给出得分或步数小于等于横轴读数的对局比例。")
    for col, (arm, label, color, dash) in enumerate(SERIES):
        x = [26, 182, 364, 550][col]
        page.line(x, 84, x+25, 84, color, 1.55, dash)
        page.text(x+31, 87, label, 10)
    page.text(26, 116, "A   整局得分", 13, bold=True)
    page.text(418, 116, "B   整局步数", 13, bold=True)
    for x in (26, 418):
        page.text(x, 137, "累计对局比例（%）", 8.7, MUTED)
    largest_score = max(int(r["score"]) for arm, *_ in SERIES for r in games[arm].values())
    upper = (largest_score//10000+1)*10000
    ecdf(page, games, "score", (49, 148, 376, 317), upper, range(0,upper+1,10000), "最终游戏得分（分）")
    ecdf(page, games, "steps", (444, 148, 769, 317), 2000, range(0,2001,500), "游戏结束时的步数（步）")
    xs = [28, 355, 542, 771]
    for i, label in enumerate(("策略", "平均分", "平均步数", "达到步数上限的局数")):
        page.text(xs[i], 377, label, 9, MUTED, bold=True, align="left" if i==0 else "right")
    page.line(26, 384, 774, 384, RULE)
    for idx, (arm, label, color, dash) in enumerate(SERIES):
        y = 400+17*idx
        r = metrics[arm]
        page.line(28, y-3, 44, y-3, color, 1.4, dash)
        page.text(51, y, label, 10)
        page.text(xs[1], y, f'{float(r["mean_score"]):,.2f}', 10, align="right")
        steps = Decimal(r["mean_steps"]).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        page.text(xs[2], y, f"{steps:,.2f}", 10, align="right")
        page.text(xs[3], y, f'{r["truncated"]} / {r["games"]}', 10, align="right")
    page.line(26, 465, 774, 465, RULE)
    page.text(26, 483, "游戏在自然终局或 2,000 步时结束，首次达到 2048 后继续计分。B 图最右端的跃升包含用完步数上限的对局。", 9, MUTED)
    page.text(26, 500, "图中展示最终模型、排序器求和对照，以及移除行列或六格价值后的策略。各曲线均由相同的一组留出种子得到。", 9, MUTED)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=Path("experiments/final_ablation_20261210"))
    parser.add_argument("--out", type=Path, default=Path("results/ablation_figures"))
    parser.add_argument("--font", type=Path, default=Path("C:/Windows/Fonts/msyh.ttc"))
    parser.add_argument("--bold-font", type=Path, default=Path("C:/Windows/Fonts/msyhbd.ttc"))
    args = parser.parse_args()
    metrics, comparisons, games = load_results(args.run)
    for name, font in (("Figure", args.font), ("FigureBold", args.bold_font)):
        pdfmetrics.registerFont(TTFont(name, str(font), subfontIndex=0))
    args.out.mkdir(exist_ok=True, parents=True)
    pdf_path = args.out / "2048_ablation_figures.pdf"
    c = canvas.Canvas(str(pdf_path), pagesize=(WIDTH, HEIGHT), pageCompression=1)
    c.setTitle("2048 单步策略 · 最终消融实验")
    ablation_figure(Page(c), metrics, comparisons)
    c.showPage()
    distributions(Page(c), metrics, games)
    c.showPage()
    c.save()
    with pymupdf.open(pdf_path) as doc:
        for page, stem in zip(doc, ("figure_1_reach_2048", "figure_2_game_distributions"), strict=True):
            page.get_pixmap(dpi=300, alpha=False).save(str(args.out / (stem+".png")))
            (args.out / (stem+".svg")).write_text(page.get_svg_image(text_as_path=True), encoding="utf8")


if __name__ == "__main__":
    main()
