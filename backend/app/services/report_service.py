from pathlib import Path
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas


def generate_pdf(report_id: str, report_path: str, scan, analysis: dict, predictions: list) -> str:
    Path(report_path).parent.mkdir(parents=True, exist_ok=True)
    pdf = canvas.Canvas(report_path, pagesize=letter)
    pdf.setTitle(f"RadiaSense Report {report_id}")
    y = 740
    pdf.setFont("Helvetica-Bold", 16)
    pdf.drawString(50, y, "RadiaSense - AI Research Report")
    y -= 35
    pdf.setFont("Helvetica", 10)
    rows = [
        f"Report ID: {report_id}",
        f"Scan ID: {scan.scan_id}",
        f"Patient reference: {scan.patient_ref}",
        f"Modality: {scan.modality}",
        f"Upload date: {scan.uploaded_at.isoformat()}",
        f"Model: {analysis.get('model_name', 'Unavailable')} {analysis.get('model_version', '')}",
        f"Processing status: {analysis.get('status', 'Unavailable')}",
        "",
        "Predicted findings:",
    ]
    for item in predictions:
        score = "not available" if item["probability"] is None else f"{item['probability']:.4f}"
        rows.append(f"- {item['label']}: {score}")
    rows += [
        "",
        "Segmentation findings: No segmentation result unless a segmentation run is recorded.",
        "Reviewer comments: Not provided.",
        "Review status: " + scan.review_status,
        "",
        "LIMITATION: AI-generated research output requiring qualified human review.",
        "This output is not a diagnosis and must not direct patient treatment.",
    ]
    for row in rows:
        pdf.drawString(50, y, row[:100])
        y -= 18
        if y < 50:
            pdf.showPage()
            y = 740
    pdf.save()
    return report_path
