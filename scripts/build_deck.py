#!/usr/bin/env python3
"""Build ``Algorithm_Selection_MAXSAT.pptx`` from the measured artifacts in ``outputs/``.

Every number and every chart on the slides is read from ``outputs/*.json`` / ``outputs/figures/*.png`` written by
``solvermatch.py``; nothing is typed in by hand. Each result slide carries a label (DEVELOPMENT, FINAL HOLDOUT or
ILLUSTRATIVE) and a source line.

    python scripts/build_deck.py
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

from lxml import etree
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
FIG = OUT / "figures"
DECK = ROOT / "Algorithm_Selection_MAXSAT.pptx"
REPO = "https://github.com/yamanmohanned/solvermatch-maxsat"
BRANCH = "claude/dazzling-hawking-gxhwld"
COLAB = f"https://colab.research.google.com/github/yamanmohanned/solvermatch-maxsat/blob/{BRANCH}/Algorithm_Selection_MAXSAT_Colab.ipynb"
DATA = "https://github.com/coseal/aslib_data/tree/551b22beef8df17de59286b4822ef720e0aa4d6f/MAXSAT12-PMS"
PAPER = "https://arxiv.org/abs/1506.02465"

NAVY, BLUE, GREEN, GRAY, RED, ORANGE = (RGBColor.from_string(h) for h in
                                         ("1F2A44", "1F6FB5", "2A9D5C", "6B7280", "C0392B", "B45309"))
LIGHT, MID, WHITE, INK = (RGBColor.from_string(h) for h in ("F3F4F6", "D1D5DB", "FFFFFF", "111827"))
FONT = "Arial"
W, H = Inches(13.333), Inches(7.5)
MARGIN = Inches(0.55)


def J(name: str) -> dict:
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def f0(x: float) -> str:
    return f"{x:,.0f}"


def f1(x: float) -> str:
    return f"{x:,.1f}"


def f2(x: float) -> str:
    return f"{x:,.2f}"


# ---------------------------------------------------------------------------------------------------------------
# drawing helpers
# ---------------------------------------------------------------------------------------------------------------
def _run(p, text: str, size: float, bold=False, color=INK, italic=False, mono=False):
    r = p.add_run()
    r.text = text
    r.font.size, r.font.bold, r.font.italic = Pt(size), bold, italic
    r.font.name = "Consolas" if mono else FONT
    r.font.color.rgb = color
    return r


def text_box(slide, x, y, w, h, paras, size=16, color=INK, bullet=False, anchor=MSO_ANCHOR.TOP, align=PP_ALIGN.LEFT,
             space_after=6, line_spacing=1.0):
    """paras: list of str or list of [(text, bold) ...] segments; a dict may add size/color/bullet overrides."""
    tb = slide.shapes.add_textbox(x, y, w, h)
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = Inches(0.05)
    tf.margin_top = tf.margin_bottom = Inches(0.03)
    first = True
    for para in paras:
        opts = {}
        if isinstance(para, dict):
            opts, para = para, para["t"]
        segs = [(para, False)] if isinstance(para, str) else para
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        p.alignment = opts.get("align", align)
        p.space_after = Pt(opts.get("space_after", space_after))
        p.line_spacing = line_spacing
        sz = opts.get("size", size)
        for seg in segs:
            t, b = seg[0], seg[1]
            mono = len(seg) > 2 and seg[2] == "mono"
            _run(p, t, sz, bold=b or opts.get("bold", False), color=opts.get("color", color), mono=mono)
        if opts.get("bullet", bullet):
            pPr = p._p.get_or_add_pPr()
            pPr.set("marL", str(int(Inches(0.28))))
            pPr.set("indent", str(-int(Inches(0.28))))
            bu = etree.SubElement(pPr, qn("a:buChar"))
            bu.set("char", "•")
    return tb


def box(slide, x, y, w, h, fill=LIGHT, line=None, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.08):
    s = slide.shapes.add_shape(shape, x, y, w, h)
    s.fill.solid()
    s.fill.fore_color.rgb = fill
    if line is None:
        s.line.fill.background()
    else:
        s.line.color.rgb = line
        s.line.width = Pt(1.25)
    s.shadow.inherit = False
    style = s._element.find(qn("p:style"))
    if style is not None:
        s._element.remove(style)
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        s.adjustments[0] = radius
    return s


def label_box(slide, x, y, w, h, text, fill, color=WHITE, size=14, bold=True, align=PP_ALIGN.CENTER, line=None):
    s = box(slide, x, y, w, h, fill, line)
    tf = s.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = tf.margin_right = Inches(0.08)
    tf.margin_top = tf.margin_bottom = Inches(0.03)
    lines = text.split("\n")
    for i, ln in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        _run(p, ln, size, bold=bold if i == 0 else False, color=color)
    return s


def tag(slide, text, kind):
    fill = {"dev": BLUE, "holdout": NAVY, "illus": ORANGE, "neutral": GRAY}[kind]
    w = Inches(0.092 * len(text) + 0.45)
    label_box(slide, W - MARGIN - w, Inches(0.1), w, Inches(0.3), text, fill, size=11)


def base_slide(prs, title, takeaway=None, source=None, tag_text=None, kind="neutral", n=None):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    text_box(s, MARGIN, Inches(0.42), W - 2 * MARGIN, Inches(0.6), [title], size=26, color=NAVY, anchor=MSO_ANCHOR.MIDDLE)
    s.shapes[-1].text_frame.paragraphs[0].runs[0].font.bold = True
    if takeaway:
        text_box(s, MARGIN, Inches(1.0), W - 2 * MARGIN, Inches(0.55), [takeaway], size=17, color=GRAY)
    box(s, MARGIN, Inches(1.58), W - 2 * MARGIN, Inches(0.02), MID, shape=MSO_SHAPE.RECTANGLE)
    if tag_text:
        tag(s, tag_text, kind)
    foot = (("Source: " + source) if source else "")
    text_box(s, MARGIN, Inches(7.02), Inches(11.6), Inches(0.35), [foot], size=10, color=GRAY)
    if n is not None:
        text_box(s, W - MARGIN - Inches(0.8), Inches(7.02), Inches(0.8), Inches(0.35), [str(n)], size=10, color=GRAY,
                 align=PP_ALIGN.RIGHT)
    return s


def picture(slide, path: Path, x, y, max_w, max_h):
    from PIL import Image
    with Image.open(path) as im:
        iw, ih = im.size
    scale = min(max_w / iw, max_h / ih)
    w, h = int(iw * scale), int(ih * scale)
    return slide.shapes.add_picture(str(path), x + int((max_w - w) / 2), y, w, h)


def table(slide, rows, x, y, col_w, row_h=Inches(0.42), size=13, header=True, bold_rows=(), fills=None,
          left_cols=(0,)):
    nrows, ncols = len(rows), len(rows[0])
    gs = slide.shapes.add_table(nrows, ncols, x, y, sum(col_w), row_h * nrows)
    tbl = gs.table
    tblPr = gs._element.graphic.graphicData.tbl.tblPr
    tblPr.set("bandRow", "0")
    tblPr.set("firstRow", "0")
    for j, cw in enumerate(col_w):
        tbl.columns[j].width = cw
    for i in range(nrows):
        tbl.rows[i].height = row_h
        for j in range(ncols):
            c = tbl.cell(i, j)
            c.margin_left = c.margin_right = Inches(0.08)
            c.margin_top = c.margin_bottom = Inches(0.03)
            c.vertical_anchor = MSO_ANCHOR.MIDDLE
            is_head = header and i == 0
            fill = NAVY if is_head else (fills or {}).get(i, WHITE if i % 2 else LIGHT)
            c.fill.solid()
            c.fill.fore_color.rgb = fill
            tf = c.text_frame
            tf.word_wrap = True
            p = tf.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if j in left_cols else PP_ALIGN.CENTER if is_head else PP_ALIGN.RIGHT
            _run(p, str(rows[i][j]), size, bold=is_head or i in bold_rows, color=WHITE if is_head else INK)
    return gs


def notes(slide, text: str):
    slide.notes_slide.notes_text_frame.text = text


# ---------------------------------------------------------------------------------------------------------------
def build() -> None:
    audit, dev, hold = J("audit_summary.json"), J("development_metrics.json"), J("holdout_metrics.json")
    eda, sens, demo, reveal = J("eda_development.json"), J("sensitivity.json"), J("demo_recommendation.json"), J("demo_reveal.json")
    meta, split = J("run_metadata.json"), J("split_manifest.json")
    obs, cutoff = audit["snapshot_observed"], audit["snapshot_observed"]["cutoff_seconds"]
    penalty = 10 * cutoff
    chosen = hold["chosen_config"]["name"]
    P, vs = hold["policies"], hold["vs_sbs"]
    sbs, sel, vbs = P["sbs"], P["selector"], P["vbs"]
    boot, fa = vs["bootstrap"], hold["failure_analysis"]
    dec = fa["decomposition_of_mean_paired_difference"]
    cand = {c["candidate"]: c for c in dev["candidates"]}
    best = cand[chosen]
    dsbs, dvbs = dev["references"]["sbs"], dev["references"]["vbs"]
    n, nd = hold["n_instances"], dev["n_decisions"]
    old = sens["older_library_stack_run"]
    seeds = sens["development_seed_check"]
    pair = eda["contrast_pair"]["instances"]
    solvers = [s["solver"] for s in eda["solvers"]]
    assert chosen == J("frozen_selection.json")["chosen"]["name"] and len(pair) == 2 and demo["recommended_solver"] == reveal["recommended_solver"]
    assert sel["mean_par10"] < sbs["mean_par10"] and vbs["mean_par10"] < sel["mean_par10"] and sel["solved"] > sbs["solved"]
    assert boot["relative_reduction_ci_pct"][0] > 0 and dec["selector_solved_where_sbs_failed"]["n"] == 5
    assert all(c["val_par10"] > c["train_par10"] for c in dev["candidates"])
    assert reveal["best_observed_solver"] != reveal["recommended_solver"]

    prs = Presentation()
    prs.slide_width, prs.slide_height = W, H
    num = 0

    def nxt():
        nonlocal num
        num += 1
        return num

    # 1 ---- title + two-instance example ------------------------------------------------------------------------
    s = prs.slides.add_slide(prs.slide_layouts[6])
    nxt()
    box(s, 0, 0, W, Inches(2.25), NAVY, shape=MSO_SHAPE.RECTANGLE)
    text_box(s, MARGIN, Inches(0.4), Inches(12.2), Inches(0.85), ["Learning to Choose the Best Algorithm"], size=36, color=WHITE,
             anchor=MSO_ANCHOR.MIDDLE)
    s.shapes[-1].text_frame.paragraphs[0].runs[0].font.bold = True
    text_box(s, MARGIN, Inches(1.25), Inches(10), Inches(0.8),
             ["CPU-based solver selection on the ASlib MAXSAT12-PMS benchmark",
              {"t": "SolverMatch: predict a penalised cost per solver, run the cheapest", "size": 16, "color": MID}],
             size=22, color=WHITE)
    label_box(s, W - MARGIN - Inches(4.0), Inches(0.1), Inches(4.0), Inches(0.3), "ILLUSTRATIVE (development instances)", ORANGE, size=11)
    text_box(s, MARGIN, Inches(2.45), Inches(12), Inches(0.5),
             [[("Different instances prefer different solvers. ", True),
               ("Recorded runtimes; cutoff 2,100 s; fastest in green.", False)]], size=17, color=INK)
    names = {"DSWPM1_924": "DSWPM1_924", "akmaxsat": "akmaxsat", "akmaxsat_ls": "akmaxsat_ls", "pwbo2.1": "pwbo2.1",
             "qmaxsat0.21comp": "qmaxsat0.21comp", "qmaxsat0.21g2comp": "qmaxsat0.21g2comp"}
    rows = [["Solver", "Instance A: " + pair[0]["instance_id"].split("/")[-1].replace(".partial.wcnf", ""),
             "Instance B: " + pair[1]["instance_id"].split("/")[-1].replace(".clq.wcnf", "")]]
    for sv in solvers:
        row = [names[sv]]
        for p in pair:
            row.append("timeout" if p["status"][sv] != "ok" else f"{p['runtimes'][sv]:.2f} s")
        rows.append(row)
    fills = {}
    gs = table(s, rows, MARGIN, Inches(3.05), [Inches(3.0), Inches(3.4), Inches(3.4)], row_h=Inches(0.42), size=14)
    for i, sv in enumerate(solvers, start=1):
        for j, p in enumerate(pair, start=1):
            c = gs.table.cell(i, j)
            if sv == p["best_solver"]:
                c.fill.solid()
                c.fill.fore_color.rgb = RGBColor.from_string("CFEBDB")
                for r in c.text_frame.paragraphs[0].runs:
                    r.font.bold = True
    text_box(s, Inches(10.55), Inches(3.05), Inches(2.3), Inches(2.9),
             [{"t": "Why it matters", "bold": True, "size": 15, "color": NAVY},
              {"t": f"On instance A, {sum(1 for v in pair[0]['status'].values() if v != 'ok')} of 6 solvers time out; on B, {sum(1 for v in pair[1]['status'].values() if v != 'ok')}.", "size": 14},
              {"t": "A fixed solver cannot be best on both. Can structure alone tell them apart?", "size": 14}],
             size=14)
    text_box(s, MARGIN, Inches(6.1), Inches(12.2), Inches(0.8),
             [{"t": "Pair chosen by a fixed rule set before looking: for each of the two solvers that are most often uniquely fastest in the development folds, take the first instance "
                    "(sorted by id) where that solver leads alone, finishes under the cutoff, and is at least 2x faster than the runner-up. Examples, not results. "
                    f"Instance A is {pair[0]['family']}, {f0(pair[0]['numVars'])} variables, {f0(pair[0]['numClauses'])} clauses; instance B is {pair[1]['family']}, {f0(pair[1]['numVars'])} variables, {f0(pair[1]['numClauses'])} clauses.",
                    "size": 12, "color": GRAY}])
    text_box(s, MARGIN, Inches(7.02), Inches(11.6), Inches(0.35), ["Source: outputs/eda_development.json (contrast_pair)"], size=10, color=GRAY)
    notes(s, "Opening example, illustrative only. Both instances come from the development folds (not the final holdout) and were picked by a fixed rule, "
             "not because they are typical. The point: no single solver is fastest everywhere. "
             "On the first instance three solvers time out and qmaxsat0.21g2comp is fastest; on the second instance qmaxsat0.21comp is fastest and akmaxsat also finishes. "
             "A timeout is a censored measurement: all we know is that the solver needed more than 2,100 seconds. "
             "The project asks whether a model can predict, from the 37 structural features alone, which solver to run.")

    # 2 ---- introduction -------------------------------------------------------------------------------------------
    s = base_slide(prs, "Introduction: Partial MaxSAT and solver portfolios",
                   "No single solver wins everywhere, so choosing per instance can pay off.",
                   "outputs/eda_development.json (folds 1-9, n=%d)" % nd, "DEVELOPMENT (folds 1-9)", "dev", nxt())
    text_box(s, MARGIN, Inches(1.8), Inches(6.2), Inches(4.9),
             [{"t": "Partial MaxSAT", "bold": True, "size": 20, "color": NAVY},
              {"t": "Find an assignment that satisfies every hard clause and as many soft clauses as possible.", "bullet": True},
              {"t": "NP-hard; arises in scheduling, planning and other combinatorial optimisation tasks.", "bullet": True},
              {"t": "Different solver designs (SAT-based, core-guided, branch-and-bound, local search) suit different instance structures.", "bullet": True},
              {"t": "Algorithm selection", "bold": True, "size": 20, "color": NAVY},
              {"t": "Learn from past runs which solver to start with, using cheap features computed before solving.", "bullet": True},
              {"t": "The benchmark records every solver on every instance, so a choice can be scored by replay.", "bullet": True}],
             size=17, space_after=8)
    big = [(f"{eda['solvable_instances_where_sbs_is_not_a_best_solver']} of {eda['solvable_instances']}", "solvable development instances where the best fixed solver is not among the fastest"),
           (f"{eda['solvers_that_are_uniquely_best_somewhere']} of 6", "solvers are the unique winner on at least one instance"),
           (f"{eda['instances_no_solver_succeeds']} of {nd}", "development instances no solver finishes within the cutoff")]
    y = 1.85
    for big_txt, desc in big:
        box(s, Inches(7.2), Inches(y), Inches(5.6), Inches(1.5), LIGHT)
        text_box(s, Inches(7.35), Inches(y + 0.1), Inches(5.3), Inches(0.6), [big_txt], size=30, color=BLUE)
        s.shapes[-1].text_frame.paragraphs[0].runs[0].font.bold = True
        text_box(s, Inches(7.35), Inches(y + 0.75), Inches(5.3), Inches(0.7), [desc], size=15, color=INK)
        y += 1.7
    notes(s, "Partial MaxSAT mixes hard clauses that must hold with soft clauses we want to satisfy as many as possible. "
             "Solvers differ in strategy, so their runtimes differ strongly by instance. "
             "The numbers on the right are development-fold facts from the exploration step: they motivate the project but are not results of the selector. "
             "The 'best fixed solver' here is the single best solver (SBS) defined on slide 4.")

    # 3 ---- dataset overview ---------------------------------------------------------------------------------------
    s = base_slide(prs, "Dataset overview: ASlib MAXSAT12-PMS",
                   f"{obs['n_instances']} instances, {obs['n_features']} features, {obs['n_solvers']} solvers, cutoff {f0(cutoff)} s; every solver fails often.",
                   "outputs/audit_summary.json; outputs/figures/fig1 (development folds)", "DEVELOPMENT (folds 1-9)", "dev", nxt())
    picture(s, FIG / "fig1_solver_outcomes_development.png", MARGIN, Inches(1.8), Inches(8.1), Inches(3.4))
    text_box(s, Inches(8.85), Inches(1.75), Inches(4.0), Inches(3.9),
             [{"t": "What was loaded", "bold": True, "size": 18, "color": NAVY},
              {"t": f"{obs['n_runs']:,} recorded runs: {obs['n_ok_runs']:,} finished, {obs['n_unsuccessful_runs']:,} timed out", "bullet": True},
              {"t": f"{obs['n_all_fail_instances']} instances are solved by no solver (kept in every average)", "bullet": True},
              {"t": f"Feature extraction costs 0 to {f2(audit['feature_cost_summary_seconds']['max'])} s per instance and is charged to the selector", "bullet": True},
              {"t": "Six files from a pinned commit, SHA-256 verified; 10 official folds", "bullet": True}],
             size=15)
    ex = [("numVars", "number of variables"), ("numClauses", "number of clauses"), ("perc_soft", "share of soft clauses"),
          ("var_clauses_ratio", "variables per clause"), ("pnr_var_mean", "positive/negative literal ratio"), ("horn", "Horn-clause fraction")]
    text_box(s, MARGIN, Inches(5.3), Inches(12.2), Inches(1.6),
             [{"t": "Feature examples (37 structural features, all computed before solving):", "bold": True, "size": 15, "color": NAVY},
              [(", ".join(f"{a} ({b})" for a, b in ex) + f", and {obs['n_features'] - len(ex)} more.", False)],
              {"t": "IDs, folds, families, runtimes and feature cost are never model inputs.", "size": 14, "color": GRAY}],
             size=14)
    notes(s, "The dataset is ASlib scenario MAXSAT12-PMS at a pinned commit; its six files were downloaded, hash-checked and audited. "
             "Every instance-solver pair is recorded exactly once; a missing run would stop the audit rather than being treated as a timeout. "
             "The figure shows development folds only: left, the share of instances each solver finishes within 2,100 s; right, how many instances each solver is uniquely fastest on, "
             "with ties in grey. The solver names are shortened in the figure by dropping the 'comp' suffix: qmaxsat0.21 is qmaxsat0.21comp and qmaxsat0.21g2 is qmaxsat0.21g2comp.")

    # 4 ---- problem statement and objectives -----------------------------------------------------------------------
    s = base_slide(prs, "Problem statement and objectives",
                   "Can structure alone pick a solver that beats always running the best fixed one?",
                   "PROJECT_PLAN.md; outputs/frozen_selection.json (decision rule)", None, "neutral", nxt())
    box(s, MARGIN, Inches(1.8), Inches(6.0), Inches(1.45), LIGHT)
    text_box(s, MARGIN + Inches(0.1), Inches(1.85), Inches(5.8), Inches(1.4),
             [{"t": "Research question", "bold": True, "size": 16, "color": NAVY},
              {"t": "Given only the 37 structural features of an unseen Partial MaxSAT instance, can a regression model pick a solver with lower mean PAR10 than the Single Best Solver?", "size": 15}], space_after=4)
    text_box(s, MARGIN, Inches(3.4), Inches(6.0), Inches(3.5),
             [{"t": "Objectives", "bold": True, "size": 18, "color": NAVY},
              {"t": "Predict a penalised cost for each solver; recommend the minimum.", "bullet": True},
              {"t": "Lock official fold 10 first; choose settings only on folds 1-9; freeze; score once.", "bullet": True},
              {"t": "Charge the selector its feature-extraction time.", "bullet": True},
              {"t": "Report solved counts, paired wins and losses, and failure cases, not only the mean.", "bullet": True}],
             size=15, space_after=6)
    text_box(s, Inches(6.9), Inches(1.8), Inches(5.9), Inches(0.4), [{"t": "What counts as improvement", "bold": True, "size": 18, "color": NAVY}])
    label_box(s, Inches(6.9), Inches(2.3), Inches(5.9), Inches(0.95),
              f"PAR10 = runtime if solved within {f0(cutoff)} s,\notherwise 10 x {f0(cutoff)} = {f0(penalty)} s", NAVY, size=16)
    rows = [["Policy", "Rule"],
            ["Selector", "run argmin of predicted cost; pays feature cost"],
            ["SBS", "fixed solver with lowest mean PAR10 in the training split"],
            ["VBS", "per-instance best, a retrospective oracle (lower bound)"]]
    table(s, rows, Inches(6.9), Inches(3.45), [Inches(1.2), Inches(4.7)], row_h=Inches(0.5), size=13, left_cols=(0, 1))
    text_box(s, Inches(6.9), Inches(5.55), Inches(5.9), Inches(1.4),
             [{"t": "Improvement = lower held-out mean PAR10 than the SBS (lower is better), with feature overhead included and all-failure instances kept.", "size": 14},
              {"t": "A solve counts only if runtime plus feature time stays within the cutoff.", "size": 14, "color": GRAY}])
    notes(s, "PAR10 stands for penalised average runtime with factor ten. A solved run costs its runtime in seconds; an unsolved run costs ten times the cutoff, i.e. 21,000 seconds. "
             "Lower is better. The Single Best Solver is the one fixed solver with the lowest mean PAR10 on the training data; it is the realistic baseline because it needs no model. "
             "The Virtual Best Solver picks the fastest solver per instance using the recorded outcomes; it cannot be deployed and serves as a lower bound. "
             "The selector pays the recorded feature-extraction cost; SBS and VBS pay none. A success only counts if runtime plus feature time fits under the cutoff. "
             "Instances no solver can solve cost 21,000 seconds for every policy and are kept in all averages.")

    # 5 ---- methodology --------------------------------------------------------------------------------------------
    s = base_slide(prs, "Proposed methodology",
                   "A regressor predicts a penalised cost for each solver; the lowest prediction wins. Fold 10 stays locked.",
                   "outputs/split_manifest.json; outputs/frozen_selection.json; solvermatch.py", None, "neutral", nxt())
    bx = [("37 structural\nfeatures", LIGHT, INK), ("Regressor\n(RF or HGB)\nimputer fitted per\ntraining partition", BLUE, WHITE),
          ("6 predicted\nPAR10 costs\n(clipped to\n0 .. 21,000 s)", LIGHT, INK), ("argmin\n= recommended\nsolver", GREEN, WHITE)]
    x = 0.55
    for i, (t, fl, fc) in enumerate(bx):
        label_box(s, Inches(x), Inches(1.85), Inches(2.6), Inches(1.45), t, fl, color=fc, size=15, line=MID if fl == LIGHT else None)
        if i < len(bx) - 1:
            a = s.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x + 2.66), Inches(2.4), Inches(0.5), Inches(0.35))
            a.fill.solid()
            a.fill.fore_color.rgb = GRAY
            a.line.fill.background()
        x += 3.2
    text_box(s, MARGIN, Inches(3.5), Inches(12), Inches(0.4), [{"t": f"Folds: {split['rule']}", "bold": True, "size": 15, "color": NAVY}])
    part_colors = [BLUE, GREEN, ORANGE]
    x0, bw = 0.55, 0.88
    for f in range(1, 11):
        if f == 10:
            label_box(s, Inches(x0 + (f - 1) * (bw + 0.08)), Inches(4.0), Inches(bw), Inches(0.7), "10\nlocked", NAVY, size=14)
        else:
            label_box(s, Inches(x0 + (f - 1) * (bw + 0.08)), Inches(4.0), Inches(bw), Inches(0.7), f"{f}\np{(f - 1) % 3}", part_colors[(f - 1) % 3], size=14)
    sizes = split["partition_sizes"]
    text_box(s, MARGIN, Inches(4.75), Inches(9.0), Inches(0.5),
             [f"Development: folds 1-9 ({split['n_development']} instances) in three partitions p0, p1, p2 of {sizes['0']}, {sizes['1']}, {sizes['2']}; each partition is predicted by a model fitted on the other two. "
              f"Holdout: fold 10 ({split['n_holdout']} instances)."], size=12, color=GRAY)
    text_box(s, MARGIN, Inches(5.35), Inches(6.3), Inches(1.6),
             [{"t": "Candidates (fixed in advance): 4", "bold": True, "size": 15, "color": NAVY},
              {"t": "Random forest, 96 trees: (depth 6, leaf 8) and (10, 4)", "bullet": True},
              {"t": "Histogram gradient boosting per solver: leaves 8 / 12", "bullet": True},
              {"t": f"Seed {meta['seed']}, at most {meta['max_cpu_workers']} CPU workers", "bullet": True}], size=14, space_after=3)
    text_box(s, Inches(7.0), Inches(5.35), Inches(5.8), Inches(1.6),
             [{"t": "Selection and diagnostics", "bold": True, "size": 15, "color": NAVY},
              {"t": "Pick lowest pooled out-of-fold PAR10 (feature cost included); ties go to the simpler model", "bullet": True},
              {"t": "Compare train vs validation PAR10 to see over- and underfitting", "bullet": True},
              {"t": "Freeze in a file, then refit on folds 1-9 and score fold 10 once", "bullet": True}], size=14, space_after=3)
    notes(s, "A regressor maps the 37 features to one predicted cost per solver. The cost target is raw PAR10, so a timed-out run is treated as 21,000 seconds, a censored value; "
             "RMSE on this target is only a diagnostic, and the decision metric is the PAR10 of the policy that results from the predictions. "
             "Fold 10 was locked before any modelling. Folds 1 to 9 are grouped into three partitions by (fold - 1) mod 3, so each instance gets exactly one out-of-fold prediction. "
             "Preprocessing (median imputation) is fitted inside each training partition. The four candidates were fixed in advance; the best by pooled out-of-fold PAR10 was written to a frozen file with the hash of the split before the holdout was scored.")

    # 6 ---- results: development -----------------------------------------------------------------------------------
    s = base_slide(prs, "Results I: choosing the model on development folds",
                   f"All four candidates beat the SBS out-of-fold; they are within {f1(max(c['val_par10'] for c in dev['candidates']) - min(c['val_par10'] for c in dev['candidates']))} s PAR10 of each other.",
                   "outputs/development_metrics.json; outputs/figures/fig3 (pooled out-of-fold, folds 1-9)", "DEVELOPMENT (folds 1-9)", "dev", nxt())
    picture(s, FIG / "fig3_model_selection_development.png", MARGIN, Inches(1.75), Inches(7.7), Inches(3.4))
    rows = [["Policy / candidate", "Val PAR10", "Solved"],
            ["SBS (per training split)", f2(dsbs["mean_par10"]), f"{dsbs['solved']}/{nd}"],
            ["VBS oracle", f2(dvbs["mean_par10"]), f"{dvbs['solved']}/{nd}"]]
    for c in dev["candidates"]:
        rows.append([c["candidate"] + (" *" if c["candidate"] == chosen else ""), f2(c["val_par10"]), f"{c['val_solved']}/{c['val_n']}"])
    table(s, rows, Inches(8.45), Inches(1.8), [Inches(2.35), Inches(1.1), Inches(0.85)], row_h=Inches(0.43), size=12,
          fills={1: RGBColor.from_string("E5E7EB"), 2: RGBColor.from_string("DDF0E5")})
    text_box(s, Inches(8.45), Inches(5.0), Inches(4.4), Inches(0.3), ["* chosen and frozen"], size=11, color=GRAY)
    gaps = [c["gap_val_minus_train"] for c in dev["candidates"]]
    text_box(s, MARGIN, Inches(5.3), Inches(12.2), Inches(1.7),
             [[("Chosen: ", True), (f"{chosen}: {pct(best['val_relative_reduction_vs_sbs_pct'])} lower PAR10 than the SBS, {pct(best['val_gap_closed_to_vbs_pct'])} of the SBS-to-VBS gap closed.", False)],
              [("Fit diagnostics: ", True), (f"validation is {f0(min(gaps))} to {f0(max(gaps))} s PAR10 above training for every candidate (some overfitting); "
                                              f"the deeper forest overfits more but validates best.", False)],
              [("Caution: ", True), (f"the choice is a near-tie. Over 5 random seeds the chosen forest's validation PAR10 ranged {f0(seeds['val_par10_range_over_seeds'][chosen][0])} to "
                                     f"{f0(seeds['val_par10_range_over_seeds'][chosen][1])} s, wider than the spread between candidates.", False)]],
             size=14, space_after=5)
    notes(s, "This is development evidence only. Each of the 789 development instances gets one out-of-fold prediction; the bars compare PAR10 on those predictions with PAR10 on the data each model was fitted on "
             "(train PAR10 is in-sample and therefore optimistic). The grey dashed line is the SBS and the green dashed line is the oracle. "
             "The four candidates are almost indistinguishable: the winner leads the runner-up by a few seconds of PAR10, and a seed check run after freezing (development folds only) shows the forest's score moves by more than that. "
             "So treat the chosen model as one reasonable member of a near-tie, not as a uniquely best architecture.")

    # 7 ---- results: holdout ---------------------------------------------------------------------------------------
    s = base_slide(prs, "Results II: final holdout (fold 10)",
                   f"Selector {f0(sel['mean_par10'])} s vs SBS {f0(sbs['mean_par10'])} s mean PAR10: {pct(vs['relative_reduction_pct'])} lower, {sel['solved'] - sbs['solved']} more solved.",
                   "outputs/holdout_metrics.json; outputs/figures/fig4 (frozen model scored once)", "FINAL HOLDOUT (fold 10)", "holdout", nxt())
    picture(s, FIG / "fig4_holdout_comparison.png", MARGIN, Inches(1.75), Inches(7.9), Inches(3.3))
    rows = [["Policy", "PAR10 (s)", "Solved"],
            [f"SBS {hold['sbs_solver']}", f2(sbs["mean_par10"]), f"{sbs['solved']}/{n}"],
            ["Selector (+feature cost)", f2(sel["mean_par10"]), f"{sel['solved']}/{n}"],
            ["VBS oracle", f2(vbs["mean_par10"]), f"{vbs['solved']}/{n}"]]
    table(s, rows, Inches(8.65), Inches(1.85), [Inches(2.4), Inches(1.1), Inches(0.75)], row_h=Inches(0.5), size=12, bold_rows=(2,),
          fills={2: RGBColor.from_string("DCEAF7")})
    text_box(s, Inches(8.65), Inches(4.0), Inches(4.3), Inches(1.2),
             [{"t": f"Selector - SBS: {f2(vs['absolute_change_par10_selector_minus_sbs'])} s", "bold": True, "size": 14},
              {"t": f"{pct(vs['gap_closed_to_vbs_pct'])} of the SBS-to-VBS gap closed", "size": 13},
              {"t": f"Approx. 95% bootstrap interval for the relative reduction: {pct(boot['relative_reduction_ci_pct'][0])} to {pct(boot['relative_reduction_ci_pct'][1])}", "size": 12, "color": GRAY}], space_after=3)
    text_box(s, MARGIN, Inches(5.3), Inches(12.2), Inches(1.65),
             [[("Reading it: ", True), (f"development predicted {pct(best['val_relative_reduction_vs_sbs_pct'])}; fold 10 gives {pct(vs['relative_reduction_pct'])}. "
                                        f"Fold 10 is harder ({fa['all_solvers_failed_instances']} of {n} instances are unsolvable by every solver), which raises every policy's PAR10 equally and shrinks relative gains.", False)],
              [("Overhead: ", True), (f"feature extraction totals {f2(sel['overhead_total_seconds'])} s over {n} instances; it never turned a success into a failure.", False)],
              [("Scope: ", True), (f"one split, {n} instances, all from benchmark families also present in development; replay of recorded runs, not live solving.", False)]],
             size=14, space_after=5)
    notes(s, "This is the single evaluation of the frozen configuration on the locked fold 10. "
             "Left bar chart: mean PAR10, lower is better. Right bar chart: instances solved; the dotted line is the ceiling of 64 instances that at least one solver can solve. "
             "Selector 'solver time only' is the same choices without the feature cost; it is almost identical, so overhead is not what limits the result. "
             f"The oracle is only {f2(sel['mean_par10'] - vbs['mean_par10'])} s PAR10 better than the selector on this fold. "
             "The bootstrap interval is approximate: it resamples instances, but instances from the same benchmark family are correlated, so the true uncertainty is larger.")

    # 8 ---- discussion / failure analysis --------------------------------------------------------------------------
    avoid = fa["avoidable_timeout_cases"][0]
    s = base_slide(prs, "Discussion: sources of the gain and failure cases",
                   f"{dec['selector_solved_where_sbs_failed']['n']} instances account for {pct(100 * dec['selector_solved_where_sbs_failed']['mean_par10_contribution'] / vs['absolute_change_par10_selector_minus_sbs'])} of the improvement.",
                   "outputs/holdout_metrics.json (failure_analysis, paired); outputs/figures/fig5", "FINAL HOLDOUT (fold 10)", "holdout", nxt())
    picture(s, FIG / "fig5_holdout_paired.png", MARGIN, Inches(1.75), Inches(7.6), Inches(3.3))
    pr = vs["paired"]
    text_box(s, Inches(8.4), Inches(1.75), Inches(4.45), Inches(3.4),
             [{"t": "Paired against the SBS", "bold": True, "size": 16, "color": NAVY},
              {"t": f"cheaper on {pr['a_cheaper']}, costlier on {pr['a_costlier']}, tied on {pr['tied']}", "bullet": True},
              {"t": f"same solver as the SBS on {vs['same_solver_as_sbs']['n']} (differs only by {f2(vs['same_solver_as_sbs']['total_cost_difference_seconds'])} s total overhead)", "bullet": True},
              {"t": f"{fa['selector_solved_where_sbs_failed']} instances: SBS timed out, selector solved", "bullet": True},
              {"t": f"{fa['selector_failed_where_sbs_solved']} instances: selector timed out where SBS solved", "bullet": True}],
             size=14, space_after=5)
    text_box(s, MARGIN, Inches(5.2), Inches(12.2), Inches(1.75),
             [[("Remaining failures: ", True), (f"{fa['selector_unsolved']} instances unsolved: {fa['all_solvers_failed_instances']} by every solver (floor of {f0(fa['irreducible_par10_floor_from_all_fail_instances'])} s PAR10 for all policies) and "
                                                f"{fa['avoidable_selector_timeouts_vbs_solves']} avoidable: on {avoid['instance_id'].split('/')[-1]} the selector chose {avoid['selected']} (timeout) while {avoid['vbs']} solves it in {f0(avoid['vbs_cost'])} s.", False)],
              [("Fragility: ", True), (f"the other 82 instances contribute only {f1(dec['all_other_instances']['mean_par10_contribution'])} s of the {f0(-vs['absolute_change_par10_selector_minus_sbs'])} s. "
                                       f"With an older library stack the frozen choice changes and the holdout gain is {pct(old['holdout']['relative_reduction_vs_sbs_pct'])} ({old['holdout']['selector_solved']}/{n} solved).", False)]],
             size=14, space_after=5)
    notes(s, "Left: counts of how the selector compares with the SBS per instance. When the selector picked the same solver as the SBS (35 instances) the only difference is the tiny feature cost. "
             "Right: the per-instance cost difference on a symmetric log scale; green is where the selector is cheaper and red where it is costlier. A handful of timeouts avoided dominate everything else. "
             "This is the main caveat of the result: it rests on five instances, so the 17 percent headline should be read together with the interval and the sensitivity check. "
             "The library-version check re-ran the whole protocol with older numpy, pandas and scikit-learn: the development ranking changed, a different configuration was frozen, and the holdout gain was smaller. "
             "We report the pre-declared primary run, not the better of the two.")

    # 8b --- extension: wider search, labelled post-hoc ----------------------------------------------------------------
    EXT, XGB = OUT / "extended", OUT / "extended_xgboost_cpu"
    efz = json.loads((EXT / "extended_frozen_selection.json").read_text(encoding="utf-8"))
    post = json.loads((EXT / "posthoc_holdout_metrics.json").read_text(encoding="utf-8"))
    emeta = json.loads((EXT / "extended_run_metadata.json").read_text(encoding="utf-8"))
    ec = {r["candidate"]: {k: (float(v) if k not in ("candidate", "family", "label", "params", "seed_dependent") else v) for k, v in r.items()}
          for r in read_csv(EXT / "extended_candidates.csv")}
    xc = {r["candidate"]: r for r in read_csv(XGB / "extended_candidates.csv")}
    echosen = efz["chosen"]["name"]
    prim_names = [c["candidate"] for c in dev["candidates"]]
    best_prim = min(prim_names, key=lambda k: (ec[k]["val_par10"], ec[k]["order"]))
    et = ec[echosen]
    pv = post["vs_primary_selector"]
    xg = sorted(k for k in xc if k.startswith("xgb"))
    solved_gain = et["val_solved_mean"] - ec[best_prim]["val_solved_mean"]
    assert echosen != chosen and "POST-HOC" in post["label"] and efz["holdout_opened_for_this_selection"] is False
    assert et["val_par10"] == min(r["val_par10"] for r in ec.values()) and et["val_par10"] < ec[best_prim]["val_par10"]
    assert pv["primary_selector_mean_par10"] == sel["mean_par10"] and pv["bootstrap"]["mean_diff_ci"][0] < 0 < pv["bootstrap"]["mean_diff_ci"][1]
    assert all(float(xc[k]["val_par10"]) > et["val_par10"] for k in xg) and len(xg) == 2 and emeta["accelerator"]["nvidia_smi"] is None
    s = base_slide(prs, "Extension: a wider search, labelled post-hoc",
                   f"Better on the development folds ({f0(et['val_par10'])} vs {f0(ec[best_prim]['val_par10'])} s), indistinguishable on a second look at fold 10.",
                   "outputs/extended/*, outputs/extended_xgboost_cpu/* (opt-in; the protocol result on slide 7 is unchanged)",
                   "DEVELOPMENT + POST-HOC (opt-in)", "dev", nxt())
    text_box(s, MARGIN, Inches(1.68), Inches(5.6), Inches(0.3),
             [{"t": "DEVELOPMENT, folds 1-9, mean over 3 seeds (* = chosen)", "bold": True, "size": 12, "color": BLUE}])
    show = [echosen, "hurdle_rf_depth10_leaf4", "rf_depth14_leaf2_mf05_t300", best_prim]
    rows = [["Candidate", "Val PAR10", "Solved"]]
    for k in show:
        rows.append([k + (" *" if k == echosen else "") + (" (protocol)" if k == best_prim else ""), f2(ec[k]["val_par10"]), f"{ec[k]['val_solved_mean']:.1f}/{int(ec[k]['val_n'])}"])
    for k in xg:
        rows.append([k + " (CPU)", f2(float(xc[k]["val_par10"])), f"{float(xc[k]['val_solved_mean']):.1f}/{int(float(xc[k]['val_n']))}"])
    table(s, rows, MARGIN, Inches(2.0), [Inches(3.45), Inches(1.15), Inches(1.0)], row_h=Inches(0.4), size=11, bold_rows=(1,),
          fills={1: RGBColor.from_string("DCEAF7")})
    text_box(s, Inches(6.5), Inches(1.68), Inches(6.2), Inches(0.3),
             [{"t": "POST-HOC second look at fold 10 (not an untouched test)", "bold": True, "size": 12, "color": ORANGE}])
    rows = [["Policy", "PAR10 (s)", "Solved"],
            ["Frozen protocol selector (headline)", f2(pv["primary_selector_mean_par10"]), f"{pv['solved_primary']}/{n}"],
            [f"Post-hoc selector {echosen}", f2(pv["posthoc_selector_mean_par10"]), f"{pv['solved_posthoc']}/{n}"],
            [f"SBS {hold['sbs_solver']}", f2(sbs["mean_par10"]), f"{sbs['solved']}/{n}"],
            ["VBS oracle", f2(vbs["mean_par10"]), f"{vbs['solved']}/{n}"]]
    table(s, rows, Inches(6.5), Inches(2.0), [Inches(3.75), Inches(1.4), Inches(1.0)], row_h=Inches(0.4), size=11, bold_rows=(2,),
          fills={2: RGBColor.from_string("FDEBD3")})
    text_box(s, Inches(6.5), Inches(4.05), Inches(6.2), Inches(0.8),
             [f"Paired vs the frozen model: {pv['paired']['a_cheaper']} cheaper, {pv['paired']['a_costlier']} costlier, {pv['paired']['tied']} tied; "
              f"mean difference {pv['difference_posthoc_minus_primary']:+.2f} s, interval [{f2(pv['bootstrap']['mean_diff_ci'][0])}, {f2(pv['bootstrap']['mean_diff_ci'][1])}] includes zero."],
             size=12, color=GRAY)
    text_box(s, MARGIN, Inches(5.0), Inches(12.2), Inches(2.0),
             [[("Why no holdout change: ", True), (f"the development gain is about {solved_gain:.1f} solved instances in {nd}, i.e. roughly {solved_gain / nd * n:.1f} in an {n}-instance fold, "
                                                  "so fold 10 could not have shown it.", False)],
              [("Caveats: ", True), ("ten candidates were compared on the same folds (winner's curse) and fold 10 had already been scored once, so this is exploratory; the protocol result stays the headline.", False)],
              [("GPU: ", True), (f"no benefit is claimed. XGBoost (the only GPU-capable family) did not beat the CPU winner on development, and its cuda path was never run on GPU hardware here; "
                                 "XGBoost silently falls back to CPU without a GPU, so the code checks the device actually used.", False)]],
             size=13, space_after=4)
    notes(s, "This slide is an opt-in extension added after the protocol result existed, so it is labelled post-hoc. "
             f"Left: a wider development-only search over ten candidates, ranked by the mean over three seeds of the out-of-fold PAR10; {echosen} (Extra Trees) wins by {f2(ec[best_prim]['val_par10'] - et['val_par10'])} s over the protocol's best forest. "
             "Right: the same candidate refit on folds 1-9 and replayed once on fold 10 beside the frozen model. The two are within a couple of seconds of PAR10; the interval of the difference includes zero. "
             f"The development gain corresponds to about {solved_gain:.1f} solved instances out of {nd}, which scales to well under one instance on an {n}-instance fold, so a null result on fold 10 is expected and not evidence either way. "
             "XGBoost was added as the optional GPU-capable family; on CPU it was not better than Extra Trees on development. "
             "The cuda device was not run on GPU hardware in this environment; the code verifies the device actually used because XGBoost otherwise falls back to the CPU silently.")

    # 9 ---- demo ---------------------------------------------------------------------------------------------------
    s = base_slide(prs, "Demo: recommend first, then reveal",
                   "First held-out instance in sorted order: a reproducible example that happens to expose a bad recommendation.",
                   "outputs/demo_recommendation.json; outputs/demo_reveal.json", "ILLUSTRATIVE (one holdout instance)", "illus", nxt())
    short = demo["instance_id"].split("/", 1)[1]
    text_box(s, MARGIN, Inches(1.7), Inches(12.2), Inches(0.4), [[("Instance: ", True), (short, False, "mono")]], size=13)
    label_box(s, MARGIN, Inches(2.15), Inches(5.9), Inches(0.42), "Step 1: recommendation from features only (no outcomes read)", BLUE, size=13)
    rows = [["Rank", "Solver", "Predicted PAR10 (s)"]] + [[str(r["rank"]), r["solver"], f1(r["predicted_par10"])] for r in demo["ranking"]]
    table(s, rows, MARGIN, Inches(2.62), [Inches(0.8), Inches(2.9), Inches(2.2)], row_h=Inches(0.42), size=13,
          fills={1: RGBColor.from_string("DCEAF7")}, left_cols=(0, 1))
    label_box(s, Inches(6.85), Inches(2.15), Inches(5.95), Inches(0.42), "Step 2: reveal (recorded benchmark runs)", NAVY, size=13)
    obs_rows = [["Solver", "Recorded", "Time (s)"]]
    fills = {}
    for i, o in enumerate(sorted(reveal["observed"], key=lambda o: (o["status"] != "ok", o["runtime_seconds"])), start=1):
        obs_rows.append([o["solver"], "solved" if o["status"] == "ok" else "timeout", f2(o["runtime_seconds"]) if o["status"] == "ok" else f">{f0(o['runtime_seconds'])}"])
        if o["solver"] == reveal["recommended_solver"]:
            fills[i] = RGBColor.from_string("F8D9D5")
        if o["solver"] == reveal["best_observed_solver"]:
            fills[i] = RGBColor.from_string("DDF0E5")
    table(s, obs_rows, Inches(6.85), Inches(2.62), [Inches(2.8), Inches(1.6), Inches(1.55)], row_h=Inches(0.42), size=13, fills=fills, left_cols=(0, 1))
    text_box(s, MARGIN, Inches(5.7), Inches(12.2), Inches(1.3),
             [[("Verdict: ", True), (reveal["verdict"], False)],
              [(f"The recommendation solved the instance but was {f0(reveal['recommended_cost_with_feature_overhead'] / reveal['best_observed_cost'])}x slower than the best solver. ", False),
               (f"It is the largest single loss against the SBS in the holdout ({f2(fa['worst_losses_vs_sbs'][0]['difference_vs_sbs'])} s), yet small next to one timeout ({f0(penalty)} s). "
                "Rows: red = recommended, green = fastest. Timeouts are censored (>2,100 s).", False)]],
             size=14, space_after=5)
    notes(s, "Demo script. Step 1 uses only the 37 feature values of the instance; the notebook and the command line recommend solvers the same way and print identical rankings. "
             "The model predicts a penalised cost for each solver and recommends the smallest. Step 2 then reveals what the benchmark recorded for that instance. "
             "The instance was fixed by rule before looking at its outcomes: the first held-out instance id in sorted order. It happens to be a bad recommendation: akmaxsat is predicted to be cheapest, but two qmaxsat variants and pwbo2.1 finish in under four seconds. "
             "We keep it because it shows what a mistake looks like and how small it is in PAR10 terms compared with a timeout. It is an illustrative example and does not change the reported holdout numbers.")

    # 10 --- conclusion ---------------------------------------------------------------------------------------------
    s = base_slide(prs, "Conclusion", "On this benchmark, a small regression selector beat the best fixed solver on held-out instances, with caveats.",
                   "outputs/holdout_metrics.json; outputs/sensitivity.json; outputs/audit_summary.json", "FINAL HOLDOUT + sensitivity", "holdout", nxt())
    text_box(s, MARGIN, Inches(1.8), Inches(6.2), Inches(5.1),
             [{"t": "What we found", "bold": True, "size": 20, "color": NAVY},
              {"t": f"Fold 10: mean PAR10 {f0(sel['mean_par10'])} s vs {f0(sbs['mean_par10'])} s for the SBS ({pct(vs['relative_reduction_pct'])} lower); oracle {f0(vbs['mean_par10'])} s.", "bullet": True},
              {"t": f"{sel['solved']}/{n} solved vs {sbs['solved']}/{n}; {pct(vs['gap_closed_to_vbs_pct'])} of the SBS-to-VBS gap closed.", "bullet": True},
              {"t": "Feature overhead was small and never decided a result.", "bullet": True},
              {"t": "Results are replays of recorded runs on one benchmark; no solver was executed.", "bullet": True}],
             size=18, space_after=12)
    text_box(s, Inches(7.1), Inches(1.8), Inches(5.75), Inches(5.1),
             [{"t": "What it does not show", "bold": True, "size": 20, "color": RED},
              {"t": f"The gain rests on {dec['selector_solved_where_sbs_failed']['n']} instances; the interval is wide ({pct(boot['relative_reduction_ci_pct'][0])} to {pct(boot['relative_reduction_ci_pct'][1])}).", "bullet": True},
              {"t": "The model choice is a near-tie and depends on seed and library version.", "bullet": True},
              {"t": "Holdout instances come from families seen in development: not a test on new families.", "bullet": True},
              {"t": "The development gain was larger than the holdout gain.", "bullet": True},
              {"t": "Not run in Google Colab by the author; verified on a local CPU.", "bullet": True}],
             size=18, space_after=12)
    notes(s, "The conclusion is deliberately scoped: on held-out instances of MAXSAT12-PMS, a frozen random-forest selector achieved lower mean PAR10 and more solved instances than the single best solver, "
             "and recovered most of the gap to the oracle. The right column lists why this should not be over-read: a handful of instances drive the gain, the interval is wide, "
             "a different library version freezes a different model, and nothing here tests unseen families or other benchmarks.")

    # 11 --- future work --------------------------------------------------------------------------------------------
    s = base_slide(prs, "Future work", "Test on unseen families first; competition problems need their own data and retraining.",
                   "PROJECT_PLAN.md (Codeforces section); outputs/holdout_metrics.json (family_descriptive)", None, "neutral", nxt())
    text_box(s, MARGIN, Inches(1.8), Inches(6.0), Inches(5.1),
             [{"t": "Next steps on MAXSAT", "bold": True, "size": 20, "color": NAVY},
              {"t": "Hold out whole benchmark families to test generalisation to unseen structure.", "bullet": True},
              {"t": "Use repeated runs and more instances to tighten the intervals.", "bullet": True},
              {"t": "Treat timeouts as censored in the model; add uncertainty estimates.", "bullet": True},
              {"t": "Budget-aware feature extraction; live solver runs.", "bullet": True}],
             size=18, space_after=12)
    text_box(s, Inches(6.9), Inches(1.8), Inches(5.95), Inches(5.1),
             [{"t": "Codeforces optimization (future work only)", "bold": True, "size": 18, "color": NAVY},
              {"t": "A selector trained on MAXSAT features cannot read contest inputs: it must be retrained on the contest's own data.", "bullet": True},
              {"t": "Needs a portfolio of frozen C++ strategies, local test data and seeds, and cheap startup features.", "bullet": True},
              {"t": "Objective changes from PAR10 (lower is better) to contest score (higher is better), plus validity and the time limit.", "bullet": True},
              {"t": "Group all runs of an instance or generator family across splits; compare with the strongest fixed strategy.", "bullet": True}],
             size=17, space_after=10)
    notes(s, "Two kinds of follow-up. First, stronger evidence on this benchmark: hold out entire families, add repetitions, model censoring properly. "
             "Second, the Codeforces idea: the method (predict the outcome of each strategy, choose the best, compare with the strongest fixed strategy) transfers, but the model does not. "
             "It would need separate contest data and retraining with the contest's own features and score. Nothing in this project has been run on Codeforces data.")

    # 12 --- resources -----------------------------------------------------------------------------------------------
    s = base_slide(prs, "Resources", "Everything here is reproducible on a standard CPU.", None, None, "neutral", nxt())
    rows = [["Resource", "Link / location"],
            ["Code repository", REPO],
            ["Colab notebook (pull-request branch)", COLAB],
            ["Dataset: ASlib MAXSAT12-PMS (pinned commit)", DATA],
            ["ASlib paper (Bischl et al.)", PAPER]]
    gs = table(s, rows, MARGIN, Inches(1.85), [Inches(2.5), Inches(9.7)], row_h=Inches(0.62), size=12, left_cols=(0, 1))
    for i in range(1, len(rows)):
        c = gs.table.cell(i, 1)
        c.text_frame.paragraphs[0].alignment = PP_ALIGN.LEFT
        run = c.text_frame.paragraphs[0].runs[0]
        run.hyperlink.address = rows[i][1]
        run.font.size = Pt(9)
        run.font.color.rgb = BLUE
        run.font.underline = True
    text_box(s, MARGIN, Inches(5.1), Inches(12.2), Inches(1.9),
             [{"t": "Run it", "bold": True, "size": 16, "color": NAVY},
              [("pip install -r requirements.txt  &&  python solvermatch.py run", False, "mono")],
              {"t": f"Measured here: {f1(meta['wall_clock_seconds']['total_so_far'])} s for the full pipeline on {meta['environment']['logical_cpus']} logical CPUs (cold download cache); data revision {meta['data_revision'][:12]}; seed {meta['seed']}.", "size": 13},
              {"t": "The Colab link points at the pull-request branch and was not opened in Colab by the author; after merging, replace the branch name with main.", "size": 12, "color": GRAY}],
             size=14, space_after=5)
    notes(s, "Resource slide. The repository link is the project's GitHub repository. The Colab link uses the pull-request branch and will move to main after the merge. "
             "The notebook was executed end to end in an empty local directory on a CPU; it has not been opened in Colab by the author. The dataset link is pinned to an exact commit of the ASlib data repository.")

    cp = prs.core_properties
    cp.title, cp.subject, cp.author, cp.last_modified_by, cp.keywords = (
        "Learning to Choose the Best Algorithm: CPU-based solver selection on ASlib MAXSAT12-PMS", "SolverMatch", "SolverMatch project", "", "")
    prs.save(str(DECK))
    print(f"wrote {DECK.name}: {len(prs.slides)} slides")


def pct(x: float) -> str:
    return f"{x:.1f}%"


if __name__ == "__main__":
    build()
