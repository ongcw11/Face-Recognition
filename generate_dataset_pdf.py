from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Image, Paragraph
from reportlab.lib.styles import getSampleStyleSheet
import pandas as pd
import os

df = pd.read_csv("students.csv")

styles = getSampleStyleSheet()
styleN = styles["Normal"]

table_data = [["Photo", "Student ID", "Student Name", "Course", "Award"]]  # headers

for _, row in df.iterrows():
    photo_path = os.path.join("photos", f"{row['student_id']}.png")
    try:
        img = Image(photo_path, width=80, height=80)
    except:
        img = "No Image"
    table_data.append([
        img,
        Paragraph(str(row["student_id"]), styleN),
        Paragraph(str(row["student_name"]), styleN),
        Paragraph(str(row["course"]), styleN),
        Paragraph(str(row["studentAward"]), styleN)
    ])

file_path = os.path.join("output", "student_dataset.pdf")
pdf = SimpleDocTemplate(file_path, pagesize=A4)
table = Table(table_data, colWidths=[90, 90, 120, 140, 90])

table.setStyle(TableStyle([
    ("BACKGROUND", (0,0), (-1,0), colors.grey),
    ("TEXTCOLOR", (0,0), (-1,0), colors.whitesmoke),
    ("ALIGN", (0,0), (-1,-1), "CENTER"),
    ("VALIGN", (0,0), (-1,-1), "MIDDLE"),
    ("FONTNAME", (0,0), (-1,0), "Helvetica-Bold"),
    ("GRID", (0,0), (-1,-1), 1, colors.black),
    ("BACKGROUND", (0,1), (-1,-1), colors.beige),
]))

pdf.build([table])
print(f" PDF generated: {file_path}")
