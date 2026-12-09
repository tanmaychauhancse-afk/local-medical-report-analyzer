from fpdf import FPDF
from fpdf.enums import XPos, YPos

pdf = FPDF()
pdf.add_page()
pdf.set_font("Helvetica", "B", 14)
pdf.cell(0, 10, "APEX DIAGNOIICS & PATHOLOGY LAB", new_x=XPos.LMARGIN, new_y=YPos.NEXT, align="C")

pdf.set_font("Helvetica","",10)
pdf.cell(0, 8, "Patient Name: Dummy Patient     |   Age / Sex: 42 Year / F  |   Date: 2026-11-30", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
pdf.ln(5)

pdf.set_font("Helvetica","B",10)
headers = ["Test Name", "Result", "Unit","Biological Ref. Interval"]

widths = [75, 30, 35, 50]

for h,w in zip(headers, widths):
    pdf.cell(w, 8, h, border=1)
pdf.ln()

rows = [ 
    ["Haemoglobin (Hb)", "9.2", "g/dL", "12.0 - 15.5"],
    ["hbA1c (Glycated Hemoglobin)", "7.8", "%", "4.0 - 5.6"],
    ["TSH Ultra Sensitive", "2.4", "uIU/mL","0.4 - 4.2"],
    ["25-OH Vitamin D Total","14.5","ng/mL","30.0 - 100.0"]
]

pdf.set_font("helvetica", "", 10)
for row in rows: 
    for val, w in zip(row, widths): 
        pdf.cell(w, 8, val, border=1)
    pdf.ln()

pdf.output("data/sample_reports/mock_abnormal_report.pdf")
print("Saved data/sample_reports/mock_abnormal_report.pdf")