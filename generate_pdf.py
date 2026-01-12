import os
import pandas as pd
from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Paragraph, Image
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet
import json
import time

CSV_PATH = "students.csv"
PHOTO_PATH = "photos"
PDF_PATH = "dataset_report.pdf"

class WebIntegratedPDFGenerator:

    def __init__(self, status_callback=None):
        self.status_callback = status_callback
        self.generation_active = False
        
    def log_status(self, message, status_type="info"):
        if self.status_callback:
            self.status_callback(message, status_type)
        else:
            # Fallback: save to status file for web interface
            status_data = {
                "timestamp": time.time(),
                "message": message,
                "type": status_type
            }
            try:
                with open("pdf_generation_status.json", "w") as f:
                    json.dump(status_data, f)
            except:
                pass
    
    def generate_pdf_web(self):
        self.generation_active = True
        self.log_status(" Starting PDF Report Generation", "info")
        self.log_status("="*40, "info")
        
        try:
            if not os.path.exists(CSV_PATH):
                self.log_status("No student data found.", "error")
                self.generation_active = False
                return False

            self.log_status("Reading student data from CSV...", "info")
            df = pd.read_csv(CSV_PATH)
            student_count = len(df)
            self.log_status(f"Found {student_count} students in database", "info")
            
            self.log_status("Creating PDF document...", "info")
            doc = SimpleDocTemplate(PDF_PATH, pagesize=letter)
            elements = []
            style = getSampleStyleSheet()
            styleN = style["BodyText"]

            table_data = [["Photo", "Student ID", "Student Name", "Course", "Award"]]

            self.log_status("Processing student photos and data...", "info")
            for index, row in df.iterrows():
                student_id = row['student_id']
                student_name = row['student_name']
                
                self.log_status(f"Processing {student_name} ({student_id})...", "info")
                
                photo_file = os.path.join(PHOTO_PATH, f"{student_id}.png")
                try:
                    img = Image(photo_file, width=60, height=60)
                except:
                    img = "No Image"
                    self.log_status(f"Warning: No photo found for {student_name}", "warning")
                
                table_data.append([
                    img,
                    Paragraph(str(student_id), styleN),
                    Paragraph(str(student_name), styleN),
                    Paragraph(str(row["course"]), styleN),
                    Paragraph(str(row["studentAward"]), styleN)
                ])

            self.log_status("Applying table styling...", "info")
            table = Table(table_data, colWidths=[70, 80, 120, 100, 80])
            table.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.gray),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.whitesmoke),
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("BOTTOMPADDING", (0, 0), (-1, 0), 12),
                ("GRID", (0, 0), (-1, -1), 1, colors.black),
            ]))

            elements.append(table)
            
            self.log_status("Building PDF document...", "info")
            doc.build(elements)
            
            self.log_status(f" PDF Report Generated Successfully!", "success")
            self.log_status(f"PDF saved to: {PDF_PATH}", "success")
            self.log_status(f"Report contains {student_count} students", "info")
            
            self.generation_active = False
            return True
            
        except Exception as e:
            self.log_status(f" PDF generation failed: {str(e)}", "error")
            self.generation_active = False
            return False
    
    def get_generation_status(self):
        return {
            "active": self.generation_active,
            "timestamp": time.time()
        }

def generate_pdf(status_callback=None):
    generator = WebIntegratedPDFGenerator(status_callback)
    return generator.generate_pdf_web()

def main():
    pass

if __name__ == "__main__":
    main()
