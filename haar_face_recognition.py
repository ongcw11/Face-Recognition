import cv2
import pandas as pd
import os
import qrcode
from pyzbar.pyzbar import decode
import numpy as np
import time
from datetime import datetime
import json
import importlib.util
from logger import logger
from ceremony_display import ceremony_display

CSV_PATH = "students.csv"
PHOTO_PATH = "photos"
MODEL_PATH = "trainer.yml"
DATASET_PATH = "dataset"
QRCODES_PATH = "qrcodes"

class QRCodeManager:
    
    @staticmethod
    def generate_qrcode(student_id):
        os.makedirs(QRCODES_PATH, exist_ok=True)
        qr_path = os.path.join(QRCODES_PATH, f"{student_id}.png")
        
        qr = qrcode.QRCode(version=1, box_size=10, border=5)
        qr.add_data(student_id)
        qr.make(fit=True)
        img = qr.make_image(fill='black', back_color='white')
        img.save(qr_path)
        
        return qr_path
    
    @staticmethod
    def generate_all_qrcodes():
        df = pd.read_csv(CSV_PATH)
        
        for _, student in df.iterrows():
            student_id = student['student_id']
            QRCodeManager.generate_qrcode(student_id)
    
    @staticmethod
    def display_qrcode(student_id, fullscreen=False):
        qr_path = os.path.join(QRCODES_PATH, f"{student_id}.png")
        
        if not os.path.exists(qr_path):
            return
        
        # Read student info
        df = pd.read_csv(CSV_PATH)
        student_info = df[df["student_id"] == student_id]
        
        if student_info.empty:
            return
        
        # Load QR code image
        qr_img = cv2.imread(qr_path)
        
        # Create display window
        if fullscreen:
            cv2.namedWindow("QR Code Display", cv2.WINDOW_NORMAL)
            cv2.setWindowProperty("QR Code Display", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        
        # Add student info overlay
        student_name = student_info['student_name'].values[0]
        course = student_info['course'].values[0]
        award = student_info['studentAward'].values[0]
        
        # Get QR code dimensions
        qr_height, qr_width = qr_img.shape[:2]
        
        # Create info display with matching height
        info_img = np.ones((qr_height, 600, 3), dtype=np.uint8) * 255
        
        # Calculate text positions based on QR code height
        text_y_start = qr_height // 6
        text_spacing = qr_height // 6
        
        cv2.putText(info_img, f"Student ID: {student_id}", (50, text_y_start), 
                    cv2.FONT_HERSHEY_SIMPLEX, min(1.0, qr_height/400), (0,0,0), 2)
        cv2.putText(info_img, f"Name: {student_name}", (50, text_y_start + text_spacing), 
                    cv2.FONT_HERSHEY_SIMPLEX, min(1.0, qr_height/400), (0,0,0), 2)
        cv2.putText(info_img, f"Course: {course}", (50, text_y_start + 2*text_spacing), 
                    cv2.FONT_HERSHEY_SIMPLEX, min(1.0, qr_height/400), (0,0,0), 2)
        cv2.putText(info_img, f"Award: {award}", (50, text_y_start + 3*text_spacing), 
                    cv2.FONT_HERSHEY_SIMPLEX, min(1.0, qr_height/400), (0,0,0), 2)
        cv2.putText(info_img, "Press 'P' to print, 'ESC' to close", (50, text_y_start + 4*text_spacing), 
                    cv2.FONT_HERSHEY_SIMPLEX, min(0.7, qr_height/600), (100,100,100), 2)
        
        # Combine QR code and info (now they have matching heights)
        combined_img = np.hstack([qr_img, info_img])
        
        cv2.imshow("QR Code Display", combined_img)
        
        while True:
            key = cv2.waitKey(1) & 0xFF
            if key == 27:  # ESC
                break
            elif key == ord('p') or key == ord('P'):  # Print
                break
        
        cv2.destroyAllWindows()

class QRScanner:
    
    @staticmethod
    def scan_qrcode():
        cap = cv2.VideoCapture(0)
        
        # Set camera properties for better quality
        try:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            cap.set(cv2.CAP_PROP_FPS, 30)
        except Exception:
            pass  # Use default if setting fails
        
        student_id = None
        
        # Suppress zbar warnings by redirecting stderr temporarily
        import os
        import sys
        from contextlib import redirect_stderr
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Add instructions overlay
            cv2.putText(frame, "Hold QR code in front of camera", (10, 30), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
            cv2.putText(frame, "Press ESC to cancel", (10, 60), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
            
            # Try to decode QR code with error handling
            try:
                # Suppress zbar warnings temporarily
                with open(os.devnull, 'w') as devnull:
                    with redirect_stderr(devnull):
                        decoded_objs = decode(frame)
                
                for obj in decoded_objs:
                    try:
                        raw_data = obj.data.decode("utf-8")
                        logger.info(f"QR Code raw data: '{raw_data}'")
                        
                        # Try to extract student ID from the raw data
                        # Handle different QR code formats
                        if raw_data.startswith('{') and raw_data.endswith('}'):
                            # JSON format - extract student_id
                            try:
                                payload = json.loads(raw_data)
                                if isinstance(payload, dict) and 'student_id' in payload:
                                    student_id = str(payload['student_id']).strip()
                                    logger.success(f"Extracted Student ID from JSON: '{student_id}'")
                                else:
                                    logger.warning("JSON found but no student_id field")
                                    continue
                            except json.JSONDecodeError as e:
                                logger.warning(f"Invalid JSON: {e}")
                                continue
                        elif raw_data.startswith("User."):
                            # Extract from format like "User.24WMR09268.00_Frontal_Face_..."
                            parts = raw_data.split(".")
                            if len(parts) >= 2:
                                student_id = parts[1]
                                logger.success(f"Extracted Student ID from filename: '{student_id}'")
                        else:
                            # Assume the raw data is the student ID
                            student_id = raw_data.strip()
                            logger.success(f"Raw data as Student ID: '{student_id}'")
                        
                        if student_id:
                            cv2.rectangle(frame, (obj.rect.left, obj.rect.top),
                                          (obj.rect.left + obj.rect.width, obj.rect.top + obj.rect.height),
                                          (0,255,0), 2)
                            cv2.putText(frame, f"Student ID: {student_id}", (obj.rect.left, obj.rect.top - 10),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)
                            cv2.putText(frame, "QR Code Detected! Press any key", (10, frame.shape[0] - 20),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)
                            break
                    except UnicodeDecodeError as e:
                        logger.warning(f"Unicode decode error: {e}")
                        continue
                    except Exception as e:
                        logger.warning(f"Error processing QR data: {e}")
                        continue
                        
            except Exception as e:
                pass
            
            cv2.imshow("QR Code Scanner", frame)
            if student_id is not None:
                cv2.waitKey(3000)  # Show detected QR for 3 seconds
                break
            if cv2.waitKey(1) & 0xFF == 27:
                break
        
        cap.release()
        cv2.destroyAllWindows()
        return student_id

class FaceVerifier:
    
    def __init__(self, confidence_threshold=50):  # Set to 50% for better recognition
        self.confidence_threshold = confidence_threshold
        self.lbph_raw_threshold = 70
        self.recognizer = cv2.face.LBPHFaceRecognizer_create()
        self.recognizer.read(MODEL_PATH)
        self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        self.alt_face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_alt2.xml")
        self.eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_eye_tree_eyeglasses.xml")
        
        # Load label map if it exists
        self.id_map = {}
        self.rev_map = {}
        try:
            with open("label_map.json", "r") as f:
                self.id_map = json.load(f)
            # Reverse map for debugging
            self.rev_map = {v: k for k, v in self.id_map.items()}
        except FileNotFoundError:
            logger.warning("label_map.json not found. Please run training first.")
    
    def verify_face(self, student_id, confidence_threshold=None):
        if confidence_threshold is not None:
            self.confidence_threshold = confidence_threshold
            
        print(f" Starting face verification for student ID: '{student_id}'")
        print(f" Available labels in map: {list(self.id_map.keys())}")
        
        df = pd.read_csv(CSV_PATH)
        student_info = df[df["student_id"] == student_id]
        if student_info.empty:
            print(f" Student ID '{student_id}' not found in CSV")
            print(f"   Available CSV IDs: {list(df['student_id'].values)}")
            return False, None
        
        # Get expected label from mapping
        expected_label = self.id_map.get(student_id)
        if expected_label is None:
            print(f"  Warning: Student ID '{student_id}' not found in label map")
            print(f"   Available IDs: {list(self.id_map.keys())}")
            print(f"   Will proceed with claimed ID anyway (like FaceNet)")
            # Don't return False here - continue with verification
        else:
            print(f" Found student: {student_info['student_name'].values[0]}")
            print(f" Expected label: {expected_label}")
        
        print(f" Attempting to open camera...")
        cap = cv2.VideoCapture(0)
        # Try to set higher resolution/FPS for better detection
        try:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
            cap.set(cv2.CAP_PROP_FPS, 30)
        except Exception:
            pass
        
        if not cap.isOpened():
            print(f" Failed to open camera!")
            return False, student_info.to_dict('records')[0]
        
        print(f" Camera opened successfully!")
        
        verified = False
        student_name = student_info['student_name'].values[0]
        
        # Add verification state tracking
        verification_state = "scanning"  # scanning, verifying, success
        last_verification_time = 0
        verification_delay = 2.0  # 2 seconds between verification attempts
        # Live HUD sampling state
        last_live_sample_time = 0
        live_predicted_label = None
        live_predicted_student_id = None
        live_confidence_percentage = None
        live_lbph_score = None
        
        print(f" Starting camera for face verification...")
        print(f" Entering main verification loop...")

        def align_face_by_eyes(gray_face_150):
            try:
                eyes = self.eye_cascade.detectMultiScale(gray_face_150, 1.1, 3, minSize=(20, 20))
                if len(eyes) < 2:
                    return gray_face_150
                eyes_sorted = sorted(eyes, key=lambda e: e[1])[:2]
                (x1, y1, w1, h1), (x2, y2, w2, h2) = eyes_sorted
                c1 = (x1 + w1 // 2, y1 + h1 // 2)
                c2 = (x2 + w2 // 2, y2 + h2 // 2)
                dx = c2[0] - c1[0]
                dy = c2[1] - c1[1]
                if dx == 0 and dy == 0:
                    return gray_face_150
                angle = np.degrees(np.arctan2(dy, dx))
                center = (gray_face_150.shape[1] // 2, gray_face_150.shape[0] // 2)
                M = cv2.getRotationMatrix2D(center, angle, 1.0)
                aligned = cv2.warpAffine(gray_face_150, M, (gray_face_150.shape[1], gray_face_150.shape[0]), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                return aligned
            except Exception:
                return gray_face_150
        
        # Create and size the verification window
        cv2.namedWindow("Face Verification", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("Face Verification", 1280, 720)
        
        frame_count = 0
        while True:
            frame_count += 1
            ret, img = cap.read()
            if not ret:
                print(f" Failed to read from camera on frame {frame_count}")
                break
            
            if frame_count % 30 == 0:  # Print every 30 frames (about 1 second)
                print(f" Processing frame {frame_count}, state: {verification_state}")
            
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            gray_eq = cv2.equalizeHist(gray)

            # Robust multi-try face detection
            faces = ()
            try_params = [
                (1.1, 3, (120, 120)),
                (1.1, 3, (100, 100)),
                (1.1, 3, (80, 80)),
                (1.1, 3, (60, 60)),
                (1.1, 3, (40, 40)),
                (1.1, 3, (30, 30)),
            ]
            for sf, mn, ms in try_params:
                faces = self.face_cascade.detectMultiScale(gray_eq, sf, mn, minSize=ms)
                if len(faces) > 0:
                    break
            # Fallback to alternate cascade if none found
            if len(faces) == 0 and not self.alt_face_cascade.empty():
                for sf, mn, ms in try_params:
                    faces = self.alt_face_cascade.detectMultiScale(gray_eq, sf, mn, minSize=ms)
                    if len(faces) > 0:
                        break
            
            current_time = time.time()
            
            # Add debugging info - always show face detection status
            cv2.putText(img, f"Faces detected: {len(faces)}", (10, img.shape[0] - 60), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)
            cv2.putText(img, f"State: {verification_state}", (10, img.shape[0] - 40), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)
            if expected_label is not None:
                cv2.putText(img, f"Expected Label: {expected_label}", (10, img.shape[0] - 20), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)
            else:
                cv2.putText(img, f"Unknown in training data", (10, img.shape[0] - 20), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,165,0), 2)
            
            # Draw rectangles around all detected faces
            for (x, y, w, h) in faces:
                cv2.rectangle(img, (x, y), (x+w, y+h), (0,255,255), 2)
                cv2.putText(img, "Face Detected", (x, y-10), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,255), 1)
            
            # Live lightweight prediction for HUD every ~300ms when faces are present
            if len(faces) > 0 and (current_time - last_live_sample_time) > 0.3:
                try:
                    # Process all faces and find the best match
                    best_face_idx = 0
                    best_confidence = float('inf')
                    best_predicted_id = None
                    
                    for i, (x0, y0, w0, h0) in enumerate(faces):
                        roi_live = gray[y0:y0+h0, x0:x0+w0]
                        roi_live = cv2.resize(roi_live, (150, 150))
                        roi_live = align_face_by_eyes(roi_live)
                        roi_live = cv2.equalizeHist(roi_live)
                        pred_live, conf_live = self.recognizer.predict(roi_live)
                        
                        # Check if this is the expected person with good confidence
                        if (expected_label is not None and 
                            pred_live == expected_label and 
                            conf_live < best_confidence):
                            best_face_idx = i
                            best_confidence = conf_live
                            best_predicted_id = pred_live
                    
                    # Use the best match for live HUD display
                    x0, y0, w0, h0 = faces[best_face_idx]
                    roi_live = gray[y0:y0+h0, x0:x0+w0]
                    roi_live = cv2.resize(roi_live, (150, 150))
                    roi_live = align_face_by_eyes(roi_live)
                    roi_live = cv2.equalizeHist(roi_live)
                    pred_live, conf_live = self.recognizer.predict(roi_live)
                    
                    # Map to percentage buckets (for display only)
                    if conf_live < 50:
                        conf_pct_live = 90.0
                    elif conf_live < 100:
                        conf_pct_live = 70.0
                    elif conf_live < 150:
                        conf_pct_live = 50.0
                    else:
                        conf_pct_live = 20.0
                    live_predicted_label = pred_live
                    live_predicted_student_id = self.rev_map.get(pred_live, "Unknown")
                    live_confidence_percentage = conf_pct_live
                    live_lbph_score = conf_live
                    last_live_sample_time = current_time
                except Exception:
                    pass

            # Add instructions overlay based on state
            if verification_state == "scanning":
                cv2.putText(img, f"Verifying: {student_name}", (10, 30), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
                cv2.putText(img, f"Threshold: {self.confidence_threshold}% | LBPH< {self.lbph_raw_threshold}", (10, 60), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,255), 2)
                if len(faces) == 0:
                    cv2.putText(img, "No face detected - move closer to camera", (10, 90), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,255), 2)
                else:
                    cv2.putText(img, "Face detected! Processing...", (10, 90), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)
                cv2.putText(img, "Press 'V' to capture, ESC to cancel", (10, 120), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)

                # Show live HUD values if available
                if live_lbph_score is not None:
                    color_ok = (0,255,0) if live_lbph_score < self.lbph_raw_threshold else (0,0,255)
                    cv2.putText(img, f"Live LBPH: {live_lbph_score:.1f} (need < {self.lbph_raw_threshold})", (10, 150), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color_ok, 2)
                    cv2.putText(img, f"Live Confidence: {live_confidence_percentage:.1f}% (need >= {self.confidence_threshold}%)", (10, 170), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,0), 2)
                    # Label match hint
                    if expected_label is not None and live_predicted_label is not None:
                        label_ok = (0,255,0) if live_predicted_label == expected_label else (0,0,255)
                        exp_txt = f"Label OK" if live_predicted_label == expected_label else f"Label mismatch (got {live_predicted_student_id})"
                        cv2.putText(img, exp_txt, (10, 190), cv2.FONT_HERSHEY_SIMPLEX, 0.6, label_ok, 2)
            elif verification_state == "verifying":
                cv2.putText(img, "Processing verification...", (10, 30), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,255), 2)
            elif verification_state == "success":
                cv2.putText(img, f"VERIFIED: {student_name}", (10, 30), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)
                cv2.putText(img, "Verification successful!", (10, 60), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)
            # No explicit failed state; we keep scanning continuously

            if verification_state == "scanning" and len(faces) > 0 and (current_time - last_verification_time) > verification_delay:
                print(f" Processing {len(faces)} detected face(s)...")
                verification_state = "verifying"
                last_verification_time = current_time
                
                # Process all faces and find the best match
                best_match = None
                best_confidence = float('inf')
                best_face_idx = -1
                
                for i, (x, y, w, h) in enumerate(faces):
                    roi_gray = gray[y:y+h, x:x+w]
                    
                    roi_gray = cv2.resize(roi_gray, (150, 150))
                    roi_gray = align_face_by_eyes(roi_gray)
                    roi_gray = cv2.equalizeHist(roi_gray)
                    
                    try:
                        id_pred, conf = self.recognizer.predict(roi_gray)
                        
                        if conf < 50:
                            confidence_percentage = 90.0  # High confidence
                        elif conf < 100:
                            confidence_percentage = 70.0  # Medium confidence  
                        elif conf < 150:
                            confidence_percentage = 50.0  # Low confidence
                        else:
                            confidence_percentage = 20.0  # Very low confidence
                        
                        predicted_student_id = self.rev_map.get(id_pred, "Unknown")
                        
                        print(f" Face {i+1}: {predicted_student_id} (Label: {id_pred}) - Confidence: {confidence_percentage:.1f}% - LBPH: {conf:.1f}")
                        
                        # Check if this face matches the expected student
                        if (expected_label is not None and
                            id_pred == expected_label and
                            confidence_percentage >= self.confidence_threshold and
                            conf < self.lbph_raw_threshold and
                            conf < best_confidence):
                            
                            best_match = {
                                'face_idx': i,
                                'x': x, 'y': y, 'w': w, 'h': h,
                                'id_pred': id_pred,
                                'conf': conf,
                                'confidence_percentage': confidence_percentage,
                                'predicted_student_id': predicted_student_id
                            }
                            best_confidence = conf
                            best_face_idx = i
                            
                    except Exception as e:
                        print(f" Error processing face {i+1}: {e}")
                        continue
                
                # Show results for all faces
                for i, (x, y, w, h) in enumerate(faces):
                    if i == best_face_idx:
                        # Highlight the best match
                        cv2.rectangle(img, (x, y), (x+w, y+h), (0,255,0), 3)
                        cv2.putText(img, f"BEST MATCH", (x, y-10), 
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)
                    else:
                        # Show other faces in yellow
                        cv2.rectangle(img, (x, y), (x+w, y+h), (0,255,255), 2)
                        cv2.putText(img, f"Face {i+1}", (x, y-10), 
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,255), 1)
                
                # Show debug info for the best match
                if best_match:
                    cv2.putText(img, f"Best: {best_match['predicted_student_id']} (Label: {best_match['id_pred']})", (10, 210), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,0), 2)
                    cv2.putText(img, f"Confidence: {best_match['confidence_percentage']:.1f}%", (10, 230), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,0), 2)
                    
                    print(f" Best match found: {best_match['predicted_student_id']} with LBPH score: {best_match['conf']:.1f}")
                    
                    # Check if the best match is good enough for verification
                    if (expected_label is not None and
                        best_match['id_pred'] == expected_label and
                        best_match['confidence_percentage'] >= self.confidence_threshold and
                        best_match['conf'] < self.lbph_raw_threshold):
                        
                        print(f" Automatic verification successful!")
                        verification_state = "success"
                        verified = True
                        
                        # Show success on the verified face
                        x, y, w, h = best_match['x'], best_match['y'], best_match['w'], best_match['h']
                        cv2.putText(img, f"VERIFIED: {student_name}", (x, y-10),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)
                        cv2.putText(img, f"Confidence: {best_match['confidence_percentage']:.1f}%", (x, y+h+25),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)
                        cv2.putText(img, f"LBPH Score: {best_match['conf']:.1f}", (x, y+h+50),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 2)
                        cv2.imshow("Face Verification", img)
                        cv2.waitKey(3000)  # Show success for 3 seconds
                        break
                    else:
                        print(f" Best match not sufficient for verification")
                        verification_state = "scanning"
                else:
                    print(f" No suitable match found among {len(faces)} faces")
                    verification_state = "scanning"
            
            cv2.imshow("Face Verification", img)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('r') or key == ord('R'):  # Reload/rescan
                print(f" 'R' pressed: resetting to scanning state for rescan")
                verification_state = "scanning"
                last_verification_time = 0
                continue
            if key == ord('v') or key == ord('V'):  # Capture and verify now (best-of-N)
                print(f" Manual capture triggered with 'V' key")
                if len(faces) > 0:
                    try:
                        # Process all current faces and find the best match
                        best_manual_match = None
                        best_manual_confidence = float('inf')
                        
                        for i, (x, y, w, h) in enumerate(faces):
                            roi_gray = gray[y:y+h, x:x+w]
                            roi_gray = cv2.resize(roi_gray, (150, 150))
                            roi_gray = align_face_by_eyes(roi_gray)
                            roi_gray = cv2.equalizeHist(roi_gray)
                            
                            try:
                                id_pred, conf = self.recognizer.predict(roi_gray)
                                
                                if conf < 50:
                                    confidence_percentage = 90.0
                                elif conf < 100:
                                    confidence_percentage = 70.0
                                elif conf < 150:
                                    confidence_percentage = 50.0
                                else:
                                    confidence_percentage = 20.0

                                predicted_student_id = self.rev_map.get(id_pred, "Unknown")
                                
                                print(f" (V) Face {i+1}: {predicted_student_id} (Label: {id_pred}) - Confidence: {confidence_percentage:.1f}% - LBPH: {conf:.1f}")
                                
                                # Check if this is the expected person with good confidence
                                if (expected_label is not None and
                                    id_pred == expected_label and
                                    confidence_percentage >= self.confidence_threshold and
                                    conf < self.lbph_raw_threshold and
                                    conf < best_manual_confidence):
                                    
                                    best_manual_match = {
                                        'face_idx': i,
                                        'x': x, 'y': y, 'w': w, 'h': h,
                                        'id_pred': id_pred,
                                        'conf': conf,
                                        'confidence_percentage': confidence_percentage,
                                        'predicted_student_id': predicted_student_id
                                    }
                                    best_manual_confidence = conf
                                    
                            except Exception as e:
                                print(f" (V) Error processing face {i+1}: {e}")
                                continue

                        if best_manual_match:
                            print(f" (V) Best match: {best_manual_match['predicted_student_id']} with LBPH: {best_manual_match['conf']:.1f}")
                            
                            # Show the best match result
                            cv2.putText(img, f"Best: {best_manual_match['predicted_student_id']} (Label: {best_manual_match['id_pred']})", (10, 210), 
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,0), 2)
                            cv2.putText(img, f"Confidence: {best_manual_match['confidence_percentage']:.1f}%", (10, 230), 
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,0), 2)
                            cv2.putText(img, f"LBPH Best: {best_manual_match['conf']:.1f} (Lower=Better)", (10, 250), 
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,0), 2)

                            if (expected_label is not None and
                                best_manual_match['id_pred'] == expected_label and
                                best_manual_match['confidence_percentage'] >= self.confidence_threshold and
                                best_manual_match['conf'] < self.lbph_raw_threshold):
                                
                                print(" (V) Manual verification successful!")
                                verification_state = "success"
                                verified = True
                                

                                x, y, w, h = best_manual_match['x'], best_manual_match['y'], best_manual_match['w'], best_manual_match['h']
                                cv2.putText(img, f"VERIFIED: {student_name}", (x, y-10),
                                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)
                                cv2.putText(img, f"Confidence: {best_manual_match['confidence_percentage']:.1f}%", (x, y+h+25),
                                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)
                                cv2.putText(img, f"LBPH Best: {best_manual_match['conf']:.1f}", (x, y+h+50),
                                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 2)
                                cv2.imshow("Face Verification", img)
                                cv2.waitKey(3000)
                                break
                            else:
                                print(" (V) Manual verification failed. Needs LBPH<70 and label match.")
                                verification_state = "scanning"
                        else:
                            print(" (V) No suitable match found among current faces.")
                            verification_state = "scanning"
                            
                    except Exception as e:
                        print(f" Error during (V) manual verification: {e}")
                        verification_state = "scanning"
            elif key == ord('d') or key == ord('D'): 
                print(f" Debug info requested")
                pass
            elif key == ord('+') or key == ord('='): 
                self.confidence_threshold = min(100, self.confidence_threshold + 5)
                print(f" Threshold increased to {self.confidence_threshold}%")
            elif key == ord('-') or key == ord('_'): 
                self.confidence_threshold = max(0, self.confidence_threshold - 5)
                print(f" Threshold decreased to {self.confidence_threshold}%")
            elif key == 27:  
                print(f" ESC key pressed, exiting verification")
                break

        
        print(f" Verification loop ended. Final result: verified={verified}")
        cap.release()
        cv2.destroyAllWindows()
        return verified, student_info.to_dict('records')[0]

class CeremonyDisplay:
    
    @staticmethod
    def display_ceremony_screen(student_info, fullscreen=True):
        ceremony_display.display_ceremony(
            student_info=student_info,
            algorithm_name="Haar Cascade + LBPH",
            show_animation=True,
            fullscreen=fullscreen
        )

class CeremonyFlow:
    
    @staticmethod
    def run_ceremony():
        student_id = QRScanner.scan_qrcode()
        if student_id is None:
            return
        
        face_verifier = FaceVerifier(confidence_threshold=50)
        verified, student_info = face_verifier.verify_face(student_id)
        
        if not verified:
            # Show a message that verification failed but continue
            error_img = np.ones((400, 800, 3), dtype=np.uint8) * 50
            cv2.putText(error_img, "Face Verification Failed", (100, 150), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0,0,255), 2)
            cv2.putText(error_img, f"Student ID: {student_id}", (100, 200), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,255), 2)
            cv2.putText(error_img, "Press any key to continue anyway", (100, 250), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)
            cv2.imshow("Verification Failed", error_img)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
            
            # Continue with ceremony display even if verification failed
            if student_info is None:
                # Create basic student info if none was returned
                student_info = {
                    'student_id': student_id,
                    'student_name': student_id,
                    'course': 'Unknown',
                    'studentAward': 'Unknown'
                }

        CeremonyDisplay.display_ceremony_screen(student_info)

def main_menu():
    CeremonyFlow.run_ceremony()

if __name__ == "__main__":
    CeremonyFlow.run_ceremony()
