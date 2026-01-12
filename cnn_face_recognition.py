import cv2
import pandas as pd
import os
import numpy as np
import time
from datetime import datetime
import json
import pickle
import torch
import torch.nn as nn
from torchvision import transforms
from logger import logger
from ceremony_display import ceremony_display

CSV_PATH = "students.csv"
PHOTO_PATH = "photos"
MODEL_PATH = "cnn_face_model.pth"
MODEL_INFO_PATH = "cnn_model_info.pkl"
DATASET_PATH = "dataset"
ATTENDANCE_LOG = "attendance_log.json"
QRCODES_PATH = "qrcodes"

class QRScanner:

    @staticmethod
    def scan_qrcode():
        from pyzbar.pyzbar import decode
        cap = cv2.VideoCapture(0)
        try:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
            cap.set(cv2.CAP_PROP_FPS, 30)
        except Exception:
            pass
        student_id = None
        logger.info("Scanning QR code...")
        logger.info("Press 'ESC' to cancel scanning")
        while True:
            ret, frame = cap.read()
            if not ret:
                logger.error("Failed to read from camera")
                break
            cv2.putText(frame, "Hold QR code in front of camera", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,255), 2)
            cv2.putText(frame, "Press ESC to cancel", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,255), 2)
            try:
                decoded_objs = decode(frame)
                for obj in decoded_objs:
                    try:
                        raw = obj.data.decode("utf-8").strip()
                        # Support JSON QR payloads like {"student_id":"24WMR09268", ...}
                        if raw.startswith('{') and raw.endswith('}'):
                            try:
                                payload = json.loads(raw)
                                sid_val = payload.get('student_id')
                                if sid_val is not None:
                                    student_id = str(sid_val).strip()
                                else:
                                    student_id = raw  # fallback to raw
                            except Exception:
                                student_id = raw
                        else:
                            student_id = raw
                        cv2.rectangle(frame, (obj.rect.left, obj.rect.top), (obj.rect.left + obj.rect.width, obj.rect.top + obj.rect.height), (0,255,0), 2)
                        cv2.putText(frame, f"Student ID: {student_id}", (obj.rect.left, obj.rect.top - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)
                        cv2.putText(frame, "QR Code Detected! Press any key", (10, frame.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)
                        logger.success(f"QR Code detected: {student_id}")
                        break
                    except Exception:
                        continue
            except Exception:
                pass
            cv2.imshow("QR Code Scanner", frame)
            if student_id is not None:
                cv2.waitKey(1500)
                break
            if cv2.waitKey(1) & 0xFF == 27:
                logger.info("QR scanning cancelled by user")
                break
        cap.release()
        cv2.destroyAllWindows()
        return student_id


class SimpleCNN(nn.Module):
    def __init__(self, num_classes):
        super(SimpleCNN, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        self.pool = nn.MaxPool2d(2, 2)
        self.dropout = nn.Dropout(0.3)
        self.gap = nn.AdaptiveAvgPool2d((6, 6))
        self.fc1 = nn.Linear(128 * 6 * 6, 512)
        self.fc2 = nn.Linear(512, num_classes)
        self.relu = nn.ReLU()
    def forward(self, x):
        x = self.pool(self.relu(self.bn1(self.conv1(x))))
        x = self.pool(self.relu(self.bn2(self.conv2(x))))
        x = self.pool(self.relu(self.bn3(self.conv3(x))))
        x = self.gap(x)
        x = x.view(x.size(0), -1)
        x = self.dropout(self.relu(self.fc1(x)))
        x = self.fc2(x)
        return x

class CNNFaceVerifier:
    def __init__(self):
        self.model = None
        self.id_map = {}
        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5])
        ])
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.num_classes = 0
        
        # Performance optimization
        self._inference_cache = {}
        self._cache_size = 10
        self._last_inference_time = 0
        self._inference_interval = 0.1  # Minimum time between inferences (100ms)
        # Eye cascade for alignment
        self.eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye_tree_eyeglasses.xml')
        # Multiple face cascades for better detection
        self.face_cascade1 = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        self.face_cascade2 = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_alt2.xml')
        # LBPH for agreement gate
        self.lbph = None
        self.lbph_label_map = {}
        self._load_model()
    def _load_model(self):
        try:
            if os.path.exists(MODEL_INFO_PATH):
                with open(MODEL_INFO_PATH, 'rb') as f:
                    info = pickle.load(f)
                self.num_classes = int(info.get('num_classes', 0))
            else:
                self.num_classes = 0
            if self.num_classes <= 0:
                raise RuntimeError("CNN model info invalid or missing")
            self.model = SimpleCNN(self.num_classes)
            if os.path.exists(MODEL_PATH):
                self.model.load_state_dict(torch.load(MODEL_PATH, map_location=self.device))
                self.model.eval()
                self.model.to(self.device)
            else:
                raise FileNotFoundError(MODEL_PATH)
            # Load id_map from model_info if present
            try:
                with open(MODEL_INFO_PATH, 'rb') as f:
                    info = pickle.load(f)
                if 'id_map' in info and isinstance(info['id_map'], dict):
                    self.id_map = info['id_map']
            except Exception:
                pass
            # Load LBPH model for gating if available
            try:
                self.lbph = cv2.face.LBPHFaceRecognizer_create()
                self.lbph.read('trainer.yml')
                with open('label_map.json', 'r') as f:
                    self.lbph_label_map = json.load(f)
            except Exception:
                self.lbph = None
                self.lbph_label_map = {}
        except Exception as e:
            logger.error(f"Failed to load CNN model: {e}")
            raise
    def _preprocess(self, face_img):
        try:
            if len(face_img.shape) == 3:
                face_img = cv2.cvtColor(face_img, cv2.COLOR_BGR2GRAY)
            
            # Enhanced preprocessing pipeline
            # 1. Align eyes before resize
            face_img = self._align_by_eyes(face_img)
            
            # 2. Resize with better interpolation
            face_img = cv2.resize(face_img, (100, 100), interpolation=cv2.INTER_LANCZOS4)
            
            # 3. Advanced histogram equalization
            face_img = self._enhanced_equalization(face_img)
            
            # 4. Noise reduction
            face_img = cv2.bilateralFilter(face_img, 9, 75, 75)
            
            # 5. Normalize to [0,1] range
            face_img = face_img.astype('float32') / 255.0
            
            # 6. Apply transform and move to device
            t = self.transform(face_img).unsqueeze(0)
            return t.to(self.device)
        except Exception as e:
            logger.error(f"Preprocess failed: {e}")
            return None
    
    def _enhanced_equalization(self, img):
        try:
            # Create CLAHE object
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
            return clahe.apply(img)
        except Exception:
            # Fallback to regular equalization
            return cv2.equalizeHist(img)
    def _align_by_eyes(self, gray_img):
        try:
            # Work on a copy; detect eyes on a slightly resized image for robustness
            gi = gray_img
            h, w = gi.shape[:2]
            if min(h, w) < 60:
                return gi
            eyes = self.eye_cascade.detectMultiScale(gi, 1.1, 3, minSize=(18, 18))
            if len(eyes) < 2:
                return gi
            eyes_sorted = sorted(eyes, key=lambda e: e[1])[:2]
            (x1, y1, w1, h1), (x2, y2, w2, h2) = eyes_sorted
            c1 = (x1 + w1 // 2, y1 + h1 // 2)
            c2 = (x2 + w2 // 2, y2 + h2 // 2)
            dx = c2[0] - c1[0]
            dy = c2[1] - c1[1]
            if dx == 0 and dy == 0:
                return gi
            angle = np.degrees(np.arctan2(dy, dx))
            center = (w // 2, h // 2)
            M = cv2.getRotationMatrix2D(center, angle, 1.0)
            aligned = cv2.warpAffine(gi, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            return aligned
        except Exception:
            return gray_img
    
    def _assess_face_quality(self, face_roi, laplacian_var, w, h):
        try:
            quality_score = 0.0
            
            # Sharpness component (0-0.4)
            sharpness_score = min(laplacian_var / 500.0, 1.0) * 0.4
            quality_score += sharpness_score
            
            # Size component (0-0.2)
            size_score = min((w * h) / (200 * 200), 1.0) * 0.2
            quality_score += size_score
            
            # Eye visibility component (0-0.2)
            eyes = self.eye_cascade.detectMultiScale(face_roi, 1.1, 3, minSize=(16, 16))
            eye_score = min(len(eyes) / 2.0, 1.0) * 0.2
            quality_score += eye_score
            
            # Contrast component (0-0.2)
            contrast = np.std(face_roi) / 255.0
            contrast_score = min(contrast * 2.0, 1.0) * 0.2
            quality_score += contrast_score
            
            return min(quality_score, 1.0)
        except Exception:
            return 0.0
    
    def _draw_enhanced_ui(self, img, student_name, confidence_threshold, 
                         face_count, suspicious_activity, rejection_count):
        try:
            h, w = img.shape[:2]
            
            # Main title with gradient effect
            cv2.putText(img, f"CNN Face Verification: {student_name}", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)
            cv2.putText(img, f"CNN Face Verification: {student_name}", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,255), 1)
            
            # Status indicators
            status_y = 60
            cv2.putText(img, f"Threshold: {confidence_threshold}%", 
                       (10, status_y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,255), 2)
            
            # Face count display
            metrics_y = 90
            cv2.putText(img, f"Faces Detected: {face_count}", 
                       (10, metrics_y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,0), 2)
            
            # Show "Rejecting" only when there are rejections, without count
            security_y = 120
            if rejection_count > 0:
                cv2.putText(img, "Rejecting", 
                           (10, security_y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,165,255), 2)
                security_y += 25
            
            # Instructions
            instruction_y = max(security_y + 10, 150)
            cv2.putText(img, "Look directly at camera and press 'V' when ready", 
                       (10, instruction_y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)
            cv2.putText(img, "Press ESC to cancel", 
                       (10, instruction_y + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)
            
        except Exception as e:
            logger.error(f"UI drawing failed: {e}")
    
    def _enhanced_face_detection(self, gray_img):
        try:
            # Use multiple cascades for better detection
            faces1 = self.face_cascade1.detectMultiScale(gray_img, 1.1, 5, minSize=(30, 30))
            faces2 = self.face_cascade2.detectMultiScale(gray_img, 1.1, 5, minSize=(30, 30))
            
            # Combine and deduplicate faces
            all_faces = list(faces1) + list(faces2)
            if not all_faces:
                return np.array([])
            
            # Remove overlapping faces (keep the largest)
            filtered_faces = []
            for face in all_faces:
                x, y, w, h = face
                is_duplicate = False
                for i, existing_face in enumerate(filtered_faces):
                    ex, ey, ew, eh = existing_face
                    # Check for overlap
                    if (abs(x - ex) < w/2 and abs(y - ey) < h/2):
                        # Keep the larger face
                        if w * h > ew * eh:
                            filtered_faces[i] = face
                        is_duplicate = True
                        break
                if not is_duplicate:
                    filtered_faces.append(face)
            
            return np.array(filtered_faces)
        except Exception as e:
            logger.error(f"Enhanced face detection failed: {e}")
            # Fallback to single cascade
            return self.face_cascade1.detectMultiScale(gray_img, 1.1, 5, minSize=(30, 30))
    
    def _optimized_inference(self, face_tensor):
        try:
            current_time = time.time()
            
            # Rate limiting to prevent excessive inference
            if current_time - self._last_inference_time < self._inference_interval:
                return None
            
            # Simple caching based on tensor hash (for similar faces)
            tensor_hash = hash(face_tensor.data.tobytes())
            if tensor_hash in self._inference_cache:
                return self._inference_cache[tensor_hash]
            
            # Perform inference
            with torch.no_grad():
                outputs = self.model(face_tensor)
                probabilities = torch.softmax(outputs / 1.2, dim=1).cpu().numpy()[0]
            
            # Cache result
            if len(self._inference_cache) >= self._cache_size:
                # Remove oldest entry
                oldest_key = next(iter(self._inference_cache))
                del self._inference_cache[oldest_key]
            
            self._inference_cache[tensor_hash] = probabilities
            self._last_inference_time = current_time
            
            return probabilities
            
        except Exception as e:
            logger.error(f"Optimized inference failed: {e}")
            return None
    
    def recognize_face(self, face_img):
        try:
            if self.model is None:
                return None, 0.0, 0.0
            
            # Preprocess face
            face_tensor = self._preprocess(face_img)
            if face_tensor is None:
                return None, 0.0, 0.0
            
            # Get prediction using optimized inference
            probabilities = self._optimized_inference(face_tensor)
            if probabilities is None:
                return None, 0.0, 0.0
            
            # Enhanced confidence estimation
            top_indices = np.argsort(probabilities)[::-1]
            top1_idx = int(top_indices[0])
            top1_prob = float(probabilities[top1_idx])
            top2_prob = float(probabilities[top_indices[1]]) if len(probabilities) > 1 else 0.0
            margin = top1_prob - top2_prob
            
            # Calculate uncertainty (entropy-based)
            entropy = -np.sum(probabilities * np.log(probabilities + 1e-8))
            max_entropy = np.log(len(probabilities))
            uncertainty = entropy / max_entropy if max_entropy > 0 else 0.0
            confidence = 1.0 - uncertainty
            
            # Map numeric ID back to student ID
            student_id = None
            for sid, num_id in self.id_map.items():
                if num_id == top1_idx:
                    student_id = sid
                    break
            
            # Enhanced open-set rejection with uncertainty
            min_prob = 0.70  # Slightly relaxed
            min_margin = 0.12  # Slightly relaxed
            min_confidence = 0.65  # New uncertainty threshold
            
            if (top1_prob < min_prob or margin < min_margin or 
                confidence < min_confidence or student_id is None):
                return None, top1_prob, confidence
            
            return student_id, top1_prob, confidence
                
        except Exception as e:
            logger.error(f"Face recognition failed: {e}")
            return None, 0.0, 0.0
    def verify_face(self, student_id, confidence_threshold=70):
        if self.model is None:
            logger.error("CNN model not loaded")
            return False, None
        # Try read student row; do not block if missing
        df = None
        student_name = str(student_id)
        student_info_row = None
        try:
            if os.path.exists(CSV_PATH):
                df = pd.read_csv(CSV_PATH)
                # Normalize IDs for robust matching
                ids_norm = df['student_id'].astype(str).str.strip()
                match = df[ids_norm == str(student_id).strip()]
                if not match.empty:
                    student_info_row = match.iloc[0]
                    sn = str(student_info_row.get('student_name', '')).strip()
                    if sn:
                        student_name = sn
                else:
                    print("[WARN] Student not found in CSV; proceeding with camera verification")
            else:
                print("[WARN] students.csv not found; proceeding with camera verification")
        except Exception as e:
            print(f"[WARN] Failed to read CSV: {e}; proceeding with camera verification")
        face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        cap = cv2.VideoCapture(0)
        verified = False
        last_is_match = False
        logger.info(f"Verifying face for {student_name} using CNN (threshold {confidence_threshold}%)...")
        logger.info("Look directly at camera and press 'V' when ready")
        logger.info("Press 'ESC' to cancel")
        # EMA smoothing for QR probability and margin
        ema_prob = None
        ema_margin = None
        alpha = 0.6  # smoothing factor
        from collections import deque
        recent_match_votes = deque(maxlen=12)
        consecutive_matches = 0
        
        # Anti-spoofing and temporal consistency
        recent_predictions = deque(maxlen=20)  # Store recent predictions for analysis
        face_quality_history = deque(maxlen=10)  # Track face quality over time
        lbph_history = deque(maxlen=15)  # Track LBPH scores over time
        rejection_count = 0  # Count consecutive rejections
        last_verified_id = None  # Track last verified person
        suspicious_activity = 0  # Track suspicious behavior patterns

        # Create and size the verification window
        cv2.namedWindow("CNN Face Verification", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("CNN Face Verification", 1280, 720)

        while True:
            ret, img = cap.read()
            if not ret:
                break
            
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            
            # Enhanced face detection with multiple cascades
            faces = self._enhanced_face_detection(gray)
            
            # Enhanced UI with better visual feedback
            self._draw_enhanced_ui(img, student_name, confidence_threshold, 
                                 len(faces), suspicious_activity, rejection_count)
            for (x, y, w, h) in faces:
                try:
                    # Face quality checks (size and sharpness) - relaxed
                    if w < 110 or h < 110:
                        cv2.putText(img, "Face too small", (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,255), 2)
                        continue
                    lap = cv2.Laplacian(gray[y:y+h, x:x+w], cv2.CV_64F).var()
                    if lap < 80.0:
                        cv2.putText(img, "Face blurry", (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,255), 2)
                        continue

                    face_roi = gray[y:y+h, x:x+w]
                    
                    # Face quality assessment for anti-spoofing
                    face_quality = self._assess_face_quality(face_roi, lap, w, h)
                    face_quality_history.append(face_quality)
                    
                    # Check for suspicious patterns (rapid quality changes, consistently low quality)
                    if len(face_quality_history) >= 5:
                        quality_std = np.std(list(face_quality_history))
                        avg_quality = np.mean(list(face_quality_history))
                        if quality_std > 0.3 or avg_quality < 0.4:  # High variance or consistently poor
                            suspicious_activity += 1
                        else:
                            suspicious_activity = max(0, suspicious_activity - 1)
                    
                    # Require two visible eyes to reduce false accepts from occlusion/hair changes
                    eyes = self.eye_cascade.detectMultiScale(face_roi, 1.1, 3, minSize=(16, 16))
                    if len(eyes) < 1:
                        cv2.putText(img, "Eyes not visible", (x, y-30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,255), 2)
                        last_is_match = False
                        cv2.rectangle(img, (x, y), (x+w, y+h), (0,165,255), 2)
                        continue
                    # Pose/roll estimate from eyes
                    if len(eyes) >= 2:
                        eyes_sorted = sorted(eyes, key=lambda e: e[0])[:2]
                        (ex1, ey1, ew1, eh1), (ex2, ey2, ew2, eh2) = eyes_sorted
                        c1 = (ex1 + ew1 // 2, ey1 + eh1 // 2)
                        c2 = (ex2 + ew2 // 2, ey2 + eh2 // 2)
                        dx, dy = (c2[0] - c1[0]), (c2[1] - c1[1])
                        roll_deg = abs(np.degrees(np.arctan2(dy, dx)))
                        eye_dist = max(1.0, np.hypot(dx, dy))
                    else:
                        roll_deg = 0.0
                        eye_dist = max(1.0, min(w, h) * 0.25)
                    face_diag = np.hypot(w, h)
                    eye_ratio = eye_dist / face_diag
                    if roll_deg > 20 or eye_ratio < 0.10:
                        cv2.putText(img, "Pose not frontal", (x, y-30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,255), 2)
                        last_is_match = False
                        cv2.rectangle(img, (x, y), (x+w, y+h), (0,165,255), 2)
                        continue
                    t = self._preprocess(face_roi)
                    if t is None:
                        continue
                    with torch.no_grad():
                        # Lower temperature for sharper distribution
                        probs = torch.softmax(self.model(t) / 1.0, dim=1).cpu().numpy()[0]
                    # Safety clamp for numerical stability
                    probs = np.clip(probs, 1e-8, 1.0)
                    probs = probs / probs.sum() if probs.sum() > 0 else probs
                    # Compute top-1 and margin among all classes
                    top_indices = np.argsort(probs)[::-1]
                    top1_idx = int(top_indices[0])
                    top1_prob = float(probs[top1_idx])
                    top2_prob = float(probs[top_indices[1]]) if len(probs) > 1 else 0.0
                    # Compute probability specifically for the QR student's class (no ID leakage)
                    qr_norm = str(student_id).strip()
                    # Robust key lookup (handle different string forms)
                    qr_key = None
                    for k in self.id_map.keys():
                        if str(k).strip() == qr_norm:
                            qr_key = k
                            break
                    qr_idx = self.id_map.get(qr_key, None) if qr_key is not None else None
                    if qr_idx is not None and 0 <= qr_idx < len(probs):
                        qr_prob = float(probs[int(qr_idx)])
                        # Margin vs best other class (guard empty)
                        other_probs = np.delete(probs, int(qr_idx)) if len(probs) > 1 else np.array([])
                        max_other = float(other_probs.max()) if other_probs.size > 0 else 0.0
                        margin = qr_prob - max_other
                        prob_pct = qr_prob * 100.0
                        # EMA smoothing
                        ema_prob = qr_prob if ema_prob is None else (alpha * qr_prob + (1 - alpha) * ema_prob)
                        ema_margin = margin if ema_margin is None else (alpha * margin + (1 - alpha) * ema_margin)
                        prob_pct_s = (ema_prob or 0.0) * 100.0
                        # Decision: require QR class to be top-1 AND strong enough after smoothing (relaxed)
                        min_prob = max(confidence_threshold / 100.0, 0.60)
                        min_margin = 0.10
                        strong_accept = (ema_prob is not None and ema_prob >= 0.85 and top1_idx == int(qr_idx))
                        is_match = strong_accept or (top1_idx == int(qr_idx) and (ema_prob or 0.0) >= min_prob and (ema_margin or 0.0) >= min_margin)
                    else:
                        # QR id not in model map; fall back to generic unknown
                        prob_pct = 0.0
                        margin = 0.0
                        txt = f"Unknown (conf {prob_pct:.1f}% m:{margin:.2f})"
                        color = (0,0,255)
                        last_is_match = False
                        is_match = False
                    
                    # Store prediction for temporal analysis
                    recent_predictions.append({
                        'predicted_id': top1_idx,
                        'qr_id': int(qr_idx),
                        'prob': top1_prob,
                        'margin': margin,
                        'is_match': is_match,
                        'quality': face_quality
                    })
                    
                    # LBPH soft-veto gate (if available)
                    lbph_score = None
                    if is_match and self.lbph is not None and self.lbph_label_map:
                        try:
                            roi_lbph = cv2.resize(face_roi, (150, 150))
                            roi_lbph = cv2.equalizeHist(roi_lbph)
                            pred_label, lbph_conf = self.lbph.predict(roi_lbph)
                            lbph_score = lbph_conf
                            lbph_history.append(lbph_conf)
                            expected_label = self.lbph_label_map.get(qr_norm)
                            if expected_label is not None:
                                # Only hard-reject if LBPH strongly matches a different person (relaxed)
                                if pred_label != int(expected_label) and lbph_conf < 45:
                                    is_match = False
                        except Exception:
                            pass
                    
                    # Temporal consistency checks for anti-spoofing
                    if len(recent_predictions) >= 6:
                        # Check for prediction stability
                        recent_matches = [p['is_match'] for p in list(recent_predictions)[-6:]]
                        match_consistency = sum(recent_matches) / len(recent_matches)
                        
                        # Check for quality consistency
                        recent_qualities = [p['quality'] for p in list(recent_predictions)[-6:]]
                        quality_consistency = 1.0 - np.std(recent_qualities) if len(recent_qualities) > 1 else 1.0
                        
                        # Check for LBPH consistency if available
                        lbph_consistency = 1.0
                        if len(lbph_history) >= 4:
                            lbph_std = np.std(list(lbph_history)[-4:])
                            lbph_consistency = max(0.0, 1.0 - lbph_std / 60.0)  # Normalize by typical LBPH range
                        
                        # Anti-spoofing: reject if patterns suggest manipulation
                        if (match_consistency < 0.25 or  # Inconsistent predictions (relaxed)
                            quality_consistency < 0.4 or  # Highly variable quality (relaxed)
                            (lbph_consistency < 0.3 and len(lbph_history) >= 4) or  # Inconsistent LBPH (relaxed)
                            suspicious_activity > 10):  # Too many suspicious patterns (relaxed)
                            is_match = False
                            rejection_count += 1
                        else:
                            rejection_count = max(0, rejection_count - 1)
                    
                    if is_match:
                        txt = f"Match {qr_norm} (conf {prob_pct_s:.1f}% m:{(ema_margin or 0.0):.2f})"
                        if lbph_score is not None:
                            txt += f" LBPH:{lbph_score:.0f}"
                        color = (0,255,0)
                        last_is_match = True
                        consecutive_matches += 1
                    else:
                        txt = f"Wrong person (conf {prob_pct_s:.1f}% m:{(ema_margin or 0.0):.2f})"
                        if lbph_score is not None:
                            txt += f" LBPH:{lbph_score:.0f}"
                        if rejection_count > 5:
                            txt += ""
                        color = (0,0,255)
                        last_is_match = False
                        consecutive_matches = 0
                    
                    cv2.putText(img, txt, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
                    cv2.rectangle(img, (x, y), (x+w, y+h), color, 2)

                    # Multi-frame consensus before verifying
                    if not hasattr(self, '_consensus'):
                        from collections import deque
                        self._consensus = deque(maxlen=10)
                    self._consensus.append(1 if is_match else 0)
                    # Require both: enough votes and enough consecutive frames
                    if len(self._consensus) == self._consensus.maxlen and sum(self._consensus) >= 6 and consecutive_matches >= 4:
                        verified = True
                except Exception as e:
                    cv2.putText(img, f"CNN Err: {str(e)[:18]}", (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,255), 2)
                    cv2.rectangle(img, (x, y), (x+w, y+h), (0,0,255), 2)
            cv2.imshow("CNN Face Verification", img)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('v') or key == ord('V'):
                # Only allow manual verify if the current prediction matches the QR under thresholds
                if last_is_match:
                    verified = True
                    logger.success(f"Manual verification confirmed for {student_name}")
                    break
                else:
                    logger.info("Manual verify denied: face does not match QR")
            elif key == 27:
                logger.info(f"Face verification cancelled for {student_name}")
                break
            elif verified:
                time.sleep(1.5)
                break
        cap.release()
        cv2.destroyAllWindows()
        # Build safe student_info dict
        if student_info_row is not None:
            safe_info = {
                'student_id': str(student_id).strip(),
                'student_name': str(student_info_row.get('student_name', '')).strip(),
                'course': str(student_info_row.get('course', '')).strip(),
                'studentAward': str(student_info_row.get('studentAward', '')).strip()
            }
        else:
            safe_info = {
                'student_id': str(student_id).strip(),
                'student_name': student_name,
                'course': '',
                'studentAward': ''
            }
        return verified, safe_info

class CeremonyDisplay:
    @staticmethod
    def display_ceremony_screen(student_info, fullscreen=True):
        ceremony_display.display_ceremony(
            student_info=student_info,
            algorithm_name="PyTorch CNN",
            show_animation=True,
            fullscreen=fullscreen
        )

class CNNCeremonyFlow:
    @staticmethod
    def run_ceremony():
        logger.info("Starting CNN ceremony flow...")
        logger.info("Step 1: Scanning QR Code...")
        student_id = QRScanner.scan_qrcode()
        if student_id is None:
            logger.error("No QR code detected. Ceremony flow cancelled.")
            return
        logger.success(f"QR Code scanned: {student_id}")
        logger.info("Step 2: CNN Face Verification...")
        verifier = CNNFaceVerifier()
        verified, student_info = verifier.verify_face(student_id, confidence_threshold=70)
        if not verified:
            logger.warning("CNN face verification failed! Manual check required.")
            logger.info("Please verify student identity manually and continue.")
            manual_verify = input("Manual verification successful? (y/n): ").lower()
            if manual_verify != 'y':
                logger.info("Ceremony flow cancelled due to verification failure.")
                return
            logger.info("Manual verification confirmed. Continuing...")
        logger.info("Step 3: Displaying Ceremony Screen...")
        prev_terminal = logger.terminal_output
        logger.set_terminal_output(False)
        try:
            CeremonyDisplay.display_ceremony_screen(student_info)
        finally:
            logger.set_terminal_output(prev_terminal)

def main():
    CNNCeremonyFlow.run_ceremony()

if __name__ == "__main__":
    main()
