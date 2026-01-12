import qrcode
import os
import json
import time
import pandas as pd

class WebIntegratedQRGenerator:
    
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
                with open("qr_generation_status.json", "w") as f:
                    json.dump(status_data, f)
            except:
                pass
    
    def generate_qr_codes_web(self):
        self.generation_active = True
        self.log_status(" Starting QR Code Generation", "info")
        self.log_status("="*40, "info")
        
        try:
            # Check if students.csv exists
            if not os.path.exists("students.csv"):
                self.log_status("students.csv not found! Please capture some datasets first.", "error")
                self.generation_active = False
                return False
            
            # Read student data
            df = pd.read_csv("students.csv")
            student_count = len(df)
            self.log_status(f"Found {student_count} students in database", "info")
            
            # Create qrcodes directory if it doesn't exist
            os.makedirs("qrcodes", exist_ok=True)
            
            # Generate QR codes for each student
            generated_count = 0
            for index, row in df.iterrows():
                student_id = row['student_id']
                student_name = row['student_name']
                
                self.log_status(f"Generating QR code for {student_name} ({student_id})...", "info")
                
                # Create QR code data
                qr_data = {
                    "student_id": student_id,
                    "student_name": student_name,
                    "course": row.get('course', ''),
                    "award": row.get('studentAward', ''),
                    "timestamp": time.time()
                }
                
                # Convert to JSON string
                qr_json = json.dumps(qr_data)
                
                # Generate QR code
                qr = qrcode.QRCode(
                    version=1, 
                    error_correction=qrcode.constants.ERROR_CORRECT_H, 
                    box_size=10, 
                    border=4
                )
                qr.add_data(qr_json)
                qr.make(fit=True)
                
                # Create image
                img = qr.make_image(fill_color="black", back_color="white")
                
                # Save QR code
                output_path = os.path.join("qrcodes", f"{student_id}.png")
                img.save(output_path)
                
                generated_count += 1
                self.log_status(f" QR code saved: {output_path}", "success")
            
            self.log_status(f" QR Code Generation Completed!", "success")
            self.log_status(f"Generated {generated_count} QR codes in qrcodes/ directory", "success")
            self.generation_active = False
            return True
            
        except Exception as e:
            self.log_status(f" QR generation failed: {str(e)}", "error")
            self.generation_active = False
            return False
    
    def get_generation_status(self):
        return {
            "active": self.generation_active,
            "timestamp": time.time()
        }

    def generate_qr_for_student(self, student_id, student_name=None, course=None, award=None):
        try:
            # Read details from CSV if needed
            if any(v is None for v in [student_name, course, award]):
                if not os.path.exists("students.csv"):
                    self.log_status("students.csv not found to fetch student details", "warning")
                    # proceed with minimal payload
                else:
                    df = pd.read_csv("students.csv")
                    row = df[df["student_id"] == student_id]
                    if not row.empty:
                        student_name = student_name or row.iloc[0].get("student_name", "")
                        course = course or row.iloc[0].get("course", "")
                        award = award or row.iloc[0].get("studentAward", "")

            os.makedirs("qrcodes", exist_ok=True)
            self.log_status(f"Generating QR for {student_name or student_id} ({student_id})", "info")

            payload = {
                "student_id": student_id,
                "student_name": student_name or "",
                "course": course or "",
                "award": award or "",
                "timestamp": time.time()
            }

            qr = qrcode.QRCode(
                version=1,
                error_correction=qrcode.constants.ERROR_CORRECT_H,
                box_size=10,
                border=4
            )
            qr.add_data(json.dumps(payload))
            qr.make(fit=True)
            img = qr.make_image(fill_color="black", back_color="white")

            out_path = os.path.join("qrcodes", f"{student_id}.png")
            img.save(out_path)
            self.log_status(f" QR code saved: {out_path}", "success")
            return True
        except Exception as e:
            self.log_status(f" QR generation for {student_id} failed: {e}", "error")
            return False

def generate_qr_codes(status_callback=None):
    generator = WebIntegratedQRGenerator(status_callback)
    return generator.generate_qr_codes_web()

def generate_qr_codes_for_student(student_id, student_name=None, course=None, award=None, status_callback=None):
    generator = WebIntegratedQRGenerator(status_callback)
    return generator.generate_qr_for_student(student_id, student_name, course, award)

def main():
    pass

if __name__ == "__main__":
    main()  
