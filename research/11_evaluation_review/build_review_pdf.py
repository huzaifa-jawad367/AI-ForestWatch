"""Build a standalone evaluation and literature briefing from saved results."""
from pathlib import Path
import re
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import landscape, A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import (Image, PageBreak, Paragraph, SimpleDocTemplate,
                                Spacer, Table, TableStyle)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / "output/pdf/AI-ForestWatch_Literature_and_Experiment_Design.pdf"
OUT.parent.mkdir(parents=True, exist_ok=True)
INK, SUB, TEAL, PALE = map(colors.HexColor, ("#17333C","#47626D","#08786D","#EAF3F2"))
WIDTH, HEIGHT = landscape(A4)
CONTENT = WIDTH - 84
story = []
report = (HERE / "REPORT.md").read_text(encoding="utf-8-sig")


def style(name, size, lead, color=INK, font="Helvetica"):
    return ParagraphStyle(name, fontName=font, fontSize=size, leading=lead,
                          textColor=color, alignment=TA_LEFT)


TITLE = style("Title", 24, 29, INK, "Helvetica-Bold")
KICKER = style("Kicker", 9, 12, TEAL, "Helvetica-Bold")
BODY = style("Body", 11, 15, SUB)
CELL = style("Cell", 10, 13.6)
HEAD = style("Header", 10, 13, colors.white, "Helvetica-Bold")


def rich(value):
    out = []
    cursor = 0
    for m in re.finditer(r"\[([^\]]+)\]\((https?://[^)]+)\)", value):
        out.append(escape(value[cursor:m.start()]))
        out.append(f'<link href="{escape(m[2])}" color="#00766C"><u>{escape(m[1])}</u></link>')
        cursor = m.end()
    out.append(escape(value[cursor:]))
    return "".join(out)


def p(text):
    story.append(Paragraph(rich(text), BODY))
    story.append(Spacer(1, 6))


def chapter(tag, title, intro):
    if story:
        story.append(PageBreak())
    story.extend([Paragraph(tag.upper(), KICKER), Spacer(1, 5),
                  Paragraph(escape(title), TITLE), Spacer(1, 8)])
    p(intro)


def table(headers, rows, widths):
    data = [[Paragraph(rich(str(v)), HEAD) for v in headers]]
    data += [[Paragraph(rich(str(v)), CELL) for v in row] for row in rows]
    tab = Table(data, colWidths=[CONTENT*w for w in widths], repeatRows=1,
                hAlign="LEFT")
    tab.setStyle(TableStyle([
        ("BACKGROUND",(0,0),(-1,0),INK),
        ("ROWBACKGROUNDS",(0,1),(-1,-1),[PALE,colors.HexColor("#F5F8F8")]),
        ("VALIGN",(0,0),(-1,-1),"TOP"),
        ("LEFTPADDING",(0,0),(-1,-1),9),("RIGHTPADDING",(0,0),(-1,-1),9),
        ("TOPPADDING",(0,0),(-1,-1),6),("BOTTOMPADDING",(0,0),(-1,-1),6),
        ("LINEBELOW",(0,0),(-1,-1),.5,colors.white),
    ]))
    story.extend([tab, Spacer(1, 8)])


def md_table(heading):
    start = report.index("| " + heading)
    lines = report[start:].split("\n\n", 1)[0].splitlines()
    split = lambda line: [x.strip() for x in line.strip().strip("|").split("|")]
    return split(lines[0]), [split(line) for line in lines[2:]]


chapter("01 / literature", "How other studies evaluate forest maps",
        "The closest papers provide precedents for geographic validation, independent references, and false-positive control.")
heads, papers = md_table("Paper and reading pointer")
table(heads, papers[:4], [.27,.34,.39])
p("Our distinction is to show both what a cutoff fitted elsewhere delivers and how much recall the same frozen scores can attain under a common cap.")

chapter("02 / literature", "How transfer and foundation models are evaluated",
        "These papers inform the controls for the next AI-ForestWatch experiments. Click the paper titles to open the sources.")
table(heads, papers[4:], [.27,.34,.39])
p("The literature comparison is targeted. The PANGAEA row uses the publisher and author material for benchmark-level claims. Priority and first-of-its-kind claims remain unverified.")

chapter("03 / completed designs", "What AI-ForestWatch tested",
        "The unit assigned to a role is the 256 × 256 source tile. Smaller windows stay within that tile's assigned role.")
table(["Experiment","Design and controls","Question and limits"], [
    ["Track A, initial","117 archived test tiles, eight checkpoint recipes. All eligible regions under the archive protocol. Tested prevalence control and threshold baselines.","How much recall is recoverable from existing scores? Previously inspected archive."],
    ["Track B","Five 18-channel recipes × three held filename districts × three seeds. Random-16 training, validation-loss selection, separate calibration sources, stitched stride-8 inference.","How does performance vary by held district and recipe? Footprints and acquisition dates remain unverified."],
    ["Track A, follow-up","45 frozen checkpoints. Primary setting uses four local labeled tiles. Equal-information pooling and local alternatives fit on separate calibration sources.","Can recalibration improve recall within the FPR cap? Settings reuse sources and checkpoints."],
    ["Training investigation","Vanilla UNet-MS, seed 42. Two changes tested separately across three folds against archived Vanilla. District-balanced crops, or weighted CE with the original sampler and class weights.","Does training change the score ranking? Single-seed comparisons on previously inspected districts."],
], [.20,.43,.37])
p("The held-label ceiling maximizes recall at or below the chosen FPR cap. Transferred cutoffs are frozen before evaluation. Report their realized FPR with recall and precision.")
table(["Track B test fold","Train","Validation","Calibration","Test"],
      [["Karak",877,59,51,66],["Hangu",898,59,51,40],["Kohistan",781,44,51,186]],
      [.30,.17,.18,.19,.16])

chapter("04 / frozen-score results", "Karak and Hangu differ at the 5% cap",
        "Three Vanilla UNet seed curves per district. Each seed in a district shares the same held tiles.")
fig = Image(str(HERE / "low_fpr_comparison.png"), width=CONTENT*.85,
            height=CONTENT*.85*4.7/12)
story.extend([fig, Spacer(1,12)])
h,r = md_table("Vanilla at the 5% cap")
h = ["District","Transferred recall / FPR","Transferred precision","Pooled ceiling","Equal-tile ceiling","Single-tile deletion range"]
table(h,r,[.12,.20,.16,.15,.15,.22])
p("Karak's ceiling stays above Hangu's after equal-tile weighting and any single-tile deletion at 5%. Deletion ranges measure sensitivity. The 45 pooled evaluations match the archived results.")

chapter("05 / results and next design", "What the experiments support",
        "The main result depends on the false-positive budget. Controlled replication comes before stronger transfer claims.")
h,r = md_table("Pooled Vanilla ceiling")
table(h,r,[.37,.21,.21,.21])
p("Kohistan has the lowest pooled ceiling at 1%. At 5%, pooled Karak exceeds Hangu for all 15 architecture-by-seed pairs. Three transferred operating points exceeded the 5% budget across the 45 runs.")
h,r = md_table("District | Balanced sampling")
table(h,r,[.25,.39,.36])
p("Balanced sampling passed the seed-42 screen. Transferred recall and FPR both fell in all three districts. Weighted CE missed the screen. In the four-local-tile adaptation trial, the safeguard exceeded the cap in 60.7% of settings versus 6.9% for pooling.")
table(["Proposed experiment","Control and primary readout"],[
    ["Replicate balanced sampling","Pair seeds 123 and 2024 with their archived Vanilla baselines. Compare 5%-cap recall and report transferred recall, precision, and realized FPR separately."],
    ["Pilot multispectral pretraining","After verifying band units and scaling, compare frozen pretrained Prithvi, a frozen random-weight encoder with the same decoder, and a matched six-band UNet. Hold the folds and valid pixels fixed."],
], [.32,.68])
p("Archive analyses use the saved 45 maps. The next experiments above are proposals.")

doc = SimpleDocTemplate(str(OUT), pagesize=(WIDTH,HEIGHT), leftMargin=42,
                        rightMargin=42, topMargin=30, bottomMargin=36,
                        title="AI-ForestWatch literature and experiment design")


def footer(canvas, document):
    canvas.setStrokeColor(PALE)
    canvas.line(42,34,WIDTH-42,34)
    canvas.setFont("Helvetica",8)
    canvas.setFillColor(SUB)
    canvas.drawString(42,21,"AI-FORESTWATCH  /  EVALUATION REVIEW")
    canvas.drawRightString(WIDTH-42,21,f"{document.page:02d}")


doc.build(story,onFirstPage=footer,onLaterPages=footer)
print(OUT)

