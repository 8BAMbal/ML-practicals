import json
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle


def generate_report(scan, out_path):
    styles = getSampleStyleSheet()
    details = json.loads(scan.get("details") or "{}")

    rows = [
        ["Scan ID", scan["id"]],
        ["File name", scan["filename"]],
        ["Media type", scan["media_type"].title()],
        ["Scan date (UTC)", scan["created_at"]],
        ["Verdict", scan["label"]],
        ["Confidence", f"{scan['confidence']}%"],
        ["Fake probability", f"{scan['fake_probability']}%"],
    ]
    for key, value in details.items():
        rows.append([key.replace("_", " ").title(), str(value)])

    verdict_color = colors.HexColor("#c0392b") if scan["label"] == "FAKE" else colors.HexColor("#27ae60")
    table = Table(rows, colWidths=[150, 330])
    table.setStyle(TableStyle([
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("BACKGROUND", (0, 0), (0, -1), colors.whitesmoke),
        ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
        ("TEXTCOLOR", (1, 4), (1, 4), verdict_color),
        ("FONTNAME", (1, 4), (1, 4), "Helvetica-Bold"),
        ("PADDING", (0, 0), (-1, -1), 6),
    ]))

    story = [
        Paragraph("RealityLens - Detection Report", styles["Title"]),
        Spacer(1, 16), table, Spacer(1, 20),
        Paragraph(
            "<b>Disclaimer:</b> This report is produced by an automated machine-learning model. "
            "The result is a probability estimate, not proof of authenticity or manipulation, "
            "and should be combined with other verification methods.", styles["Normal"]),
    ]
    SimpleDocTemplate(out_path, pagesize=A4).build(story)