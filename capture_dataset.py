import cv2
import os
import pandas as pd
import numpy as np
import time
import json

DATASET_PATH = "dataset"
CSV_PATH = "students.csv"
PHOTO_PATH = "photos"

os.makedirs(DATASET_PATH, exist_ok=True)
os.makedirs(PHOTO_PATH, exist_ok=True)

class EnhancedFaceCapture:
    
    def __init__(self, status_callback=None):
        self.status_callback = status_callback
        
        # Robust camera opening: try common indices and backends 
        self.cam = None
        preferred_attempts = [
            (0, cv2.CAP_DSHOW),
            (0, 0),
            (1, cv2.CAP_DSHOW),
            (1, 0)
        ]
        for index, backend in preferred_attempts:
            try:
                cam = cv2.VideoCapture(index, backend) if backend != 0 else cv2.VideoCapture(index)
                if cam is not None and cam.isOpened():
                    self.cam = cam
                    self.log_status(f"Camera opened (index={index}, backend={'CAP_DSHOW' if backend==cv2.CAP_DSHOW else 'DEFAULT'})")
                    break
            except Exception as e:
                # Try next attempt
                pass
        
        if self.cam is None or not self.cam.isOpened():
            # Final fallback
            self.cam = cv2.VideoCapture(0)
            if not self.cam.isOpened():
                self.log_status(" Unable to access any webcam. Close apps using the camera (Zoom/Teams) or try a different device.", "error")
                raise RuntimeError("Webcam not available")
        
        self.face_detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        self.eye_detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_eye.xml")
        self.smile_detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_smile.xml")
        
        # Set camera properties for better quality
        self.cam.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
        self.cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
        self.cam.set(cv2.CAP_PROP_FPS, 30)
        
        # Prepare capture window explicitly
        try:
            cv2.namedWindow("Enhanced Face Capture", cv2.WINDOW_NORMAL)
            cv2.resizeWindow("Enhanced Face Capture", 1280, 720)
            cv2.moveWindow("Enhanced Face Capture", 60, 60)
        except Exception:
            pass
        
        # Capture mode
        self.capture_modes = [
            "Frontal Face (Look straight)"
        ]
        
        self.samples_per_mode = 100
        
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
                with open("capture_status.json", "w") as f:
                    json.dump(status_data, f)
            except:
                pass
    
    def detect_face_features(self, gray_img):
        eyes = self.eye_detector.detectMultiScale(gray_img, 1.1, 5)
        smiles = self.smile_detector.detectMultiScale(gray_img, 1.1, 5)
        return eyes, smiles
    
    def draw_guidelines(self, img, mode_name, count, total_samples):
        # Main instruction
        cv2.putText(img, f"Mode: {mode_name}", (10, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        
        # Progress
        cv2.putText(img, f"Progress: {count}/{total_samples}", (10, 70), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
        
        # Mode-specific instructions
        cv2.putText(img, "Look straight at camera", (10, 110), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        
        # Controls
        cv2.putText(img, "SPACE = Manual capture", (10, 150), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(img, "Q = Quit system (deletes all)", (10, 180), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
        cv2.putText(img, "ESC = Skip mode", (10, 210), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # Auto-capture info
        cv2.putText(img, "Auto-capture every 0.1s when stable", (10, 240), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        
        # Warning about quitting
        cv2.putText(img, "WARNING: Q key deletes all pictures!", (10, 270), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)
    
    def capture_mode(self, mode_name, student_id, mode_index):
        self.log_status(f"Starting capture for: {mode_name}")
        self.log_status("Please follow the on-screen instructions")
        self.log_status("Press SPACE to capture manually, Q to quit, ESC to skip mode")
        
        count = 0
        total_samples = self.samples_per_mode
        auto_capture_delay = 0.1
        last_capture_time = 0
        
        # Ensure window exists
        try:
            if cv2.getWindowProperty("Enhanced Face Capture", 0) < 0:
                cv2.namedWindow("Enhanced Face Capture", cv2.WINDOW_NORMAL)
                cv2.resizeWindow("Enhanced Face Capture", 1280, 720)
        except Exception:
            pass
        
        while count < total_samples:
            ret, img = self.cam.read()
            if not ret:
                self.log_status(" Failed to read from camera. Retrying...", "warning")
                cv2.waitKey(50)
                continue
            
            # Flip image horizontally for more intuitive interaction
            img = cv2.flip(img, 1)
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            
            # Detect faces
            faces = self.face_detector.detectMultiScale(gray, 1.1, 5, minSize=(100, 100))
            
            for (x, y, w, h) in faces:
                # Draw face rectangle only
                cv2.rectangle(img, (x, y), (x+w, y+h), (0, 255, 0), 2)
                
                # Draw guidelines
                self.draw_guidelines(img, mode_name, count, total_samples)
                
                # Show face area for better positioning
                cv2.putText(img, f"Face Detected: {w}x{h}", (x, y-30), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                
                # Auto-capture logic with delay
                current_time = time.time()
                if (len(faces) > 0 and count < total_samples and 
                    current_time - last_capture_time >= auto_capture_delay):
                    
                    # Use the first detected face for auto-capture
                    (x, y, w, h) = faces[0]
                    
                    # Check if face is stable 
                    if w >= 100 and h >= 100:
                        # Auto-capture the face
                        face_img = gray[y:y+h, x:x+w]
                        face_img = cv2.resize(face_img, (200, 200))
                        
                        filename = f"{DATASET_PATH}/User.{student_id}_{count:02d}.jpg"
                        cv2.imwrite(filename, face_img)
                        
                        count += 1
                        last_capture_time = current_time
                        self.log_status(f"AUTO-CAPTURED: {mode_name} - Sample {count}/{total_samples}", "success")
                        
                        # Visual feedback for auto-capture
                        cv2.putText(img, "AUTO-CAPTURED!", (x, y-50), 
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 3)
                        cv2.imshow("Enhanced Face Capture", img)
                        cv2.waitKey(500)  # Show feedback briefly
                        
                        # Add countdown for next auto-capture
                        for i in range(int(auto_capture_delay), 0, -1):
                            cv2.putText(img, f"Next capture in: {i}s", (10, 200), 
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
                            cv2.imshow("Enhanced Face Capture", img)
                            cv2.waitKey(1000)  # Wait 1 second
                            if cv2.waitKey(1) & 0xFF in [27, 113]:  # ESC or Q
                                break
            
            # Show window
            try:
                cv2.imshow("Enhanced Face Capture", img)
            except Exception:
                # Attempt to recreate window once
                try:
                    cv2.namedWindow("Enhanced Face Capture", cv2.WINDOW_NORMAL)
                    cv2.resizeWindow("Enhanced Face Capture", 1280, 720)
                    cv2.imshow("Enhanced Face Capture", img)
                except Exception:
                    pass
            
            key = cv2.waitKey(10) & 0xFF
            if key == 27:  # ESC
                self.log_status(f"Skipping mode: {mode_name}", "warning")
                break
            elif key == 113:  # Q key (quit)
                self.log_status("Quitting capture system", "error")
                return -1  # Special return value to indicate quit
            elif key == 32:  # SPACE
                if len(faces) > 0:
                    # Manual capture 
                    (x, y, w, h) = faces[0]
                    face_img = gray[y:y+h, x:x+w]
                    
                    # Ensure minimum size for quality
                    if w >= 100 and h >= 100:
                        # Resize to standard size for consistency
                        face_img = cv2.resize(face_img, (200, 200))
                        
                        # Save with mode information
                        filename = f"{DATASET_PATH}/User.{student_id}_{count:02d}.jpg"
                        cv2.imwrite(filename, face_img)
                        
                        count += 1
                        last_capture_time = time.time()  # Reset auto-capture timer
                        self.log_status(f"MANUAL-CAPTURED: {mode_name} - Sample {count}/{total_samples}", "success")
                        
                        # Visual feedback
                        cv2.putText(img, "MANUAL-CAPTURED!", (x, y-50), 
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 3)
                        cv2.imshow("Enhanced Face Capture", img)
                        cv2.waitKey(300)  # Show feedback briefly
                    else:
                        self.log_status("Face too small, please move closer", "warning")
                else:
                    self.log_status("No face detected, please position yourself properly", "warning")
            
            # Small delay to prevent too fast processing
            time.sleep(0.05)
        
        return count
    
    def capture_complete_dataset(self, student_id, student_name, course, award):
        self.log_status(" ENHANCED FACE CAPTURE SYSTEM", "info")
        self.log_status(f"Student: {student_name} ({student_id})", "info")
        self.log_status(f"Course: {course}", "info")
        self.log_status(f"Award: {award}", "info")
        self.log_status(f"Total samples to capture: {len(self.capture_modes) * self.samples_per_mode}", "info")
        self.log_status("Controls: SPACE = Manual capture, Q = Quit, ESC = Skip mode", "info")
        self.log_status("Auto-capture will happen every 0.1 seconds when face is stable", "info")
        self.log_status("WARNING: Quitting will delete all captured pictures!", "warning")
        
        # Capture initial photo at the start
        self.log_status("Capturing initial photo...", "info")
        self.save_final_photo(student_id)
        
        total_captured = 0
        
        for mode_index, mode_name in enumerate(self.capture_modes):
            self.log_status(f"STEP {mode_index + 1}/{len(self.capture_modes)}: {mode_name}", "info")
            self.log_status("Press SPACE to capture manually, Q to quit, ESC to skip mode", "info")
            self.log_status("Auto-capture will happen when face is stable", "info")
            
            samples_captured = self.capture_mode(mode_name, student_id, mode_index)
            
            # Check if user quit
            if samples_captured == -1:
                self.log_status("User quit capture system", "warning")
                self.log_status(f"Total samples captured so far: {total_captured}", "info")
                self.log_status("All captured pictures will be deleted!", "warning")
                
                # Clean up all captured files from this session
                self.cleanup_captured_files(student_id)
                
                return total_captured
            
            total_captured += samples_captured
            
            if samples_captured > 0:
                self.log_status(f"Captured {samples_captured} samples for {mode_name}", "success")
            else:
                self.log_status(f"Mode {mode_name} was skipped", "warning")
            
            # Brief pause between modes (unless user quit)
            if mode_index < len(self.capture_modes) - 1:
                self.log_status("Preparing for next mode...", "info")
                self.log_status("Press any key to continue or Q to quit...", "info")
                
                # Wait for user input or auto-continue after 3 seconds
                start_time = time.time()
                while time.time() - start_time < 3:
                    key = cv2.waitKey(100) & 0xFF
                    if key == 113:  # Q key
                        self.log_status("User quit capture system", "warning")
                        self.log_status(f"Total samples captured: {total_captured}", "info")
                        self.log_status("All captured pictures will be deleted!", "warning")
                        
                        # Clean up all captured files from this session
                        self.cleanup_captured_files(student_id)
                        
                        return total_captured
                    elif key != 255:  # Any other key
                        break
                    
                    # Show continue message
                    continue_img = np.zeros((200, 600, 3), dtype=np.uint8)
                    cv2.putText(continue_img, "Press any key to continue...", (50, 80), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
                    cv2.putText(continue_img, "Or wait 3 seconds to auto-continue", (50, 120), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
                    cv2.imshow("Enhanced Face Capture", continue_img)
        
        self.log_status(" DATASET CAPTURE COMPLETED!", "success")
        self.log_status(f"Total samples captured: {total_captured}", "success")
        self.log_status(f"Expected samples: {len(self.capture_modes) * self.samples_per_mode}", "info")
        
        # Save student info
        self.save_student_info(student_id, student_name, course, award)
        
        return total_captured
    
    def cleanup_captured_files(self, student_id):
        try:
            # Find all files for this student in the dataset directory
            if os.path.exists(DATASET_PATH):
                student_files = []
                for filename in os.listdir(DATASET_PATH):
                    if filename.startswith(f"User.{student_id}."):
                        file_path = os.path.join(DATASET_PATH, filename)
                        student_files.append(file_path)
                
                if student_files:
                    self.log_status(f"Cleaning up {len(student_files)} captured files for {student_id}...", "info")
                    for file_path in student_files:
                        try:
                            os.remove(file_path)
                            self.log_status(f"CLEANED: {os.path.basename(file_path)}", "info")
                        except Exception as e:
                            self.log_status(f"Could not delete {os.path.basename(file_path)}: {e}", "error")
                    self.log_status("All captured files cleaned up.", "info")
                else:
                    self.log_status("No captured files found to clean up.", "info")
            else:
                self.log_status("Dataset directory not found.", "warning")
        except Exception as e:
            self.log_status(f"Error during cleanup: {e}", "error")
    
    def save_student_info(self, student_id, student_name, course, award):   
        desired_cols = ["student_id", "student_name", "course", "studentAward", "face_id"]
        if os.path.exists(CSV_PATH):
            try:
                df = pd.read_csv(CSV_PATH)
            except Exception as e:
                self.log_status(f"Failed to read existing CSV, recreating: {e}", "warning")
                df = pd.DataFrame(columns=desired_cols)
        else:
            df = pd.DataFrame(columns=desired_cols)

        # Normalize columns
        for col in desired_cols:
            if col not in df.columns:
                df[col] = pd.Series(dtype="object")
        df = df[desired_cols]

        # Ensure face_id numeric
        if not df["face_id"].empty:
            try:
                df["face_id"] = pd.to_numeric(df["face_id"], errors="coerce")
            except Exception:
                pass

        # Update or insert
        if (df["student_id"] == student_id).any():
            df.loc[df["student_id"] == student_id, ["student_name", "course", "studentAward"]] = [student_name, course, award]
            self.log_status(f"Updated existing student record for {student_id}", "info")
        else:
            # Next face_id as integer
            if df["face_id"].notna().any():
                next_face_id = int(pd.to_numeric(df["face_id"], errors="coerce").max()) + 1
            else:
                next_face_id = 1
            new_row = pd.DataFrame([{ 
                "student_id": student_id,
                "student_name": student_name,
                "course": course,
                "studentAward": award,
                "face_id": next_face_id
            }])
            df = pd.concat([df, new_row], ignore_index=True)
            self.log_status(f"Added new student record for {student_id} with face_id {next_face_id}", "info")

        try:
            df.to_csv(CSV_PATH, index=False)
            self.log_status(f"Student information saved to {CSV_PATH}", "success")
        except Exception as e:
            self.log_status(f"Failed to write {CSV_PATH}: {e}", "error")
    
    def save_final_photo(self, student_id):
        self.log_status("Capturing final high-quality photo...", "info")
        
        # Capture a few frames and select the best one
        best_frame = None
        best_face_size = 0
        
        for _ in range(10):
            ret, img = self.cam.read()
            if ret:
                img = cv2.flip(img, 1)
                gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                faces = self.face_detector.detectMultiScale(gray, 1.1, 5)
                
                for (x, y, w, h) in faces:
                    if w * h > best_face_size:
                        best_face_size = w * h
                        best_frame = img.copy()
            
            time.sleep(0.1)
        
        if best_frame is not None:
            photo_path = os.path.join(PHOTO_PATH, f"{student_id}.png")
            cv2.imwrite(photo_path, best_frame)
            self.log_status(f"Final photo saved to {photo_path}", "success")
        else:
            self.log_status("Could not capture final photo", "warning")
    
    def cleanup(self):
        self.cam.release()
        cv2.destroyAllWindows()

def capture_dataset(student_id, student_name, course, award, sample_count=50, status_callback=None):
    if status_callback:
        status_callback("Using enhanced capture system...", "info")
    
    capture_system = EnhancedFaceCapture(status_callback)
    try:
        total_samples = capture_system.capture_complete_dataset(student_id, student_name, course, award)
        return total_samples
    finally:
        capture_system.cleanup()

def main():
    pass

if __name__ == "__main__":
    main()
