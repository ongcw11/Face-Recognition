import os
import cv2
import time
import json
import pickle
import numpy as np
import pandas as pd
from datetime import datetime
from typing import Dict, List, Tuple
from logger import logger
from ceremony_display import ceremony_display

import torch
import torch.nn.functional as F
from facenet_pytorch import InceptionResnetV1, MTCNN

CSV_PATH = "students.csv"
DATASET_PATH = "dataset"
ATTENDANCE_LOG = "attendance_log.json"

def normalize_sid(value) -> str:
    try:
        return str(value).strip().upper()
    except Exception:
        return str(value)

class QRScanner:
    @staticmethod
    def scan_qrcode():
        from pyzbar.pyzbar import decode
        cap = cv2.VideoCapture(0)
        try:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            cap.set(cv2.CAP_PROP_FPS, 30)
        except Exception:
            pass
        sid = None
        logger.info("Scanning QR code...")
        logger.info("Press 'ESC' to cancel scanning")
        while True:
            ok, frame = cap.read()
            if not ok:
                logger.error("Failed to read from camera")
                break
            cv2.putText(frame, "Hold QR code in front of camera", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,255), 2)
            cv2.putText(frame, "Press ESC to cancel", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,255), 2)
            try:
                decoded = decode(frame)
                for obj in decoded:
                    try:
                        raw = obj.data.decode('utf-8').strip()
                        # Support plain ID or JSON payloads
                        if raw.startswith('{') and raw.endswith('}'):
                            try:
                                payload = json.loads(raw)
                                # Case-insensitive extraction of student_id
                                if isinstance(payload, dict):
                                    for k, v in payload.items():
                                        if str(k).lower() == 'student_id':
                                            sid = str(v).strip()
                                            break
                            except Exception:
                                sid = None
                        else:
                            sid = raw
                        if sid:
                            sid = sid.strip()
                            cv2.rectangle(frame, (obj.rect.left, obj.rect.top), (obj.rect.left+obj.rect.width, obj.rect.top+obj.rect.height), (0,255,0), 2)
                            cv2.putText(frame, f"Student ID: {sid}", (obj.rect.left, obj.rect.top-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)
                            logger.success(f"QR Code detected: {raw}")
                            break
                    except Exception:
                        continue
            except Exception:
                pass
            cv2.imshow("QR Code Scanner", frame)
            if sid is not None:
                cv2.waitKey(1200)
                break
            if cv2.waitKey(1) & 0xFF == 27:
                logger.info("QR scanning cancelled by user")
                break
        cap.release()
        cv2.destroyAllWindows()
        return sid

class FaceNetEngine:
    def __init__(self, device=None):
        self.device = device or (torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu'))
        self.mtcnn = MTCNN(image_size=160, margin=20, post_process=True, keep_all=False, device=self.device)
        self.model = InceptionResnetV1(pretrained='vggface2').eval().to(self.device)

    @torch.no_grad()
    def embed_bgr(self, bgr: np.ndarray) -> torch.Tensor:
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        x = self.mtcnn(rgb)
        if x is None:
            return None
        x = x.unsqueeze(0).to(self.device)
        emb = self.model(x)
        emb = F.normalize(emb, p=2, dim=1)
        return emb.squeeze(0)

def build_embedding_db(dataset_dir: str, engine: FaceNetEngine) -> Tuple[Dict[str, torch.Tensor], Dict[str, int]]:
    files = sorted([f for f in os.listdir(dataset_dir) if f.lower().endswith('.jpg')])
    sid_to_embs: Dict[str, List[torch.Tensor]] = {}
    id_map: Dict[str, int] = {}
    next_id = 0
    for base in files:
        if '_' in base and base.startswith('User.'):
            parts = base.split('_')
            if len(parts) >= 2:
                sid = normalize_sid(parts[0].replace('User.', ''))
            else:
                continue
        else:
            parts = base.split('.')
            sid = normalize_sid(parts[1]) if len(parts) > 2 else None
        if not sid:
            continue
        bgr = cv2.imread(os.path.join(dataset_dir, base))
        if bgr is None:
            continue
        emb = engine.embed_bgr(bgr)
        if emb is None:
            continue
        sid_to_embs.setdefault(sid, []).append(emb)
        if sid not in id_map:
            id_map[sid] = next_id
            next_id += 1
    centroids: Dict[str, torch.Tensor] = {}
    for sid, embs in sid_to_embs.items():
        if len(embs) == 1:
            centroids[sid] = embs[0]
        else:
            stack = torch.stack(embs, dim=0)
            centroids[sid] = F.normalize(stack.mean(dim=0), p=2, dim=0)
    logger.info(f"Built FaceNet DB: {len(centroids)} identities")
    return centroids, id_map

def cosine_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(F.cosine_similarity(a.unsqueeze(0), b.unsqueeze(0)).item())

class CeremonyDisplay:
    @staticmethod
    def display(student_info, title="FACENET CEREMONY"):
        ceremony_display.display_ceremony(
            student_info=student_info,
            algorithm_name="FaceNet Deep Learning",
            show_animation=True,
            fullscreen=True
        )

def load_student_info(student_id: str) -> dict:
    if os.path.exists(CSV_PATH):
        try:
            df = pd.read_csv(CSV_PATH)
            norm = normalize_sid(student_id)
            row = df[df['student_id'].astype(str).str.strip().str.upper() == norm]
            if not row.empty:
                r = row.iloc[0]
                return {
                    'student_id': str(student_id),
                    'student_name': str(r.get('student_name','')),
                    'course': str(r.get('course','')),
                    'studentAward': str(r.get('studentAward',''))
                }
        except Exception:
            pass
    sid_norm = normalize_sid(student_id)
    return {'student_id': sid_norm, 'student_name': sid_norm, 'course': '', 'studentAward': ''}

def verify_with_facenet(target_sid: str, centroids: Dict[str, torch.Tensor], engine: FaceNetEngine) -> Tuple[bool, dict]:
    target_sid_norm = normalize_sid(target_sid)
    student_info = load_student_info(target_sid_norm)
    cap = cv2.VideoCapture(0)
    
    try:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        cap.set(cv2.CAP_PROP_FPS, 30)
    except Exception:
        pass  
    
    logger.info(f"Verifying FaceNet for {student_info.get('student_name','')}")
    
    cv2.namedWindow("FaceNet Verification", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("FaceNet Verification", 1280, 720)
    
    # Auto-verification settings
    confidence_threshold = 70  # Minimum confidence percentage for auto-verification
    consecutive_matches = 0  # Count consecutive correct matches
    required_matches = 3  # Number of consecutive matches needed for auto-verification
    last_verification_time = 0
    verification_delay = 1.0  # 1 second delay between verification attempts
    
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        
        current_time = time.time()
        emb = engine.embed_bgr(frame)
        display_label = "No face detected"
        color = (0, 255, 255)
        auto_verified = False
        
        if emb is not None:
            # compare to centroid of claimed student and also nearest other
            sims = []
            for sid, cen in centroids.items():
                sims.append((normalize_sid(sid), cosine_sim(emb, cen)))
            sims.sort(key=lambda x: x[1], reverse=True)
            best_sid, best_sim = sims[0]
            best_pct = max(0, min(100, int(round(best_sim * 100))))
            
            if best_sid == target_sid_norm:
                color = (0, 255, 0)
                display_label = f"CORRECT PERSON: {target_sid_norm} ({best_pct}%)"
                
                # Auto-verification logic
                if (best_pct >= confidence_threshold and 
                    current_time - last_verification_time > verification_delay):
                    consecutive_matches += 1
                    last_verification_time = current_time
                    
                    if consecutive_matches >= required_matches:
                        # Auto-verification successful!
                        logger.success(f"FaceNet auto-verification successful! Confidence: {best_pct}%")
                        display_label = f"VERIFIED: {target_sid_norm} ({best_pct}%)"
                        cv2.putText(frame, display_label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)
                        cv2.putText(frame, "Verification successful!", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)
                        cv2.imshow("FaceNet Verification", frame)
                        cv2.waitKey(2000) 
                        cap.release()
                        cv2.destroyAllWindows()
                        return True, student_info
                else:
                    # Reset consecutive matches if confidence is too low
                    if best_pct < confidence_threshold:
                        consecutive_matches = 0
            else:
                color = (0, 0, 255)
                display_label = f"WRONG PERSON: {best_sid} ({best_pct}%)"
                consecutive_matches = 0  # Reset on wrong person
        
        # Display status information
        cv2.putText(frame, display_label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        cv2.putText(frame, f"Threshold: {confidence_threshold}% | Matches: {consecutive_matches}/{required_matches}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,255), 2)
        cv2.putText(frame, "V to verify manually, ESC to cancel", (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)
        
        cv2.imshow("FaceNet Verification", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == 27:
            break
        if key in (ord('v'), ord('V')):
            # Manual verify trigger
            label = f"CORRECT PERSON: {normalize_sid(target_sid)} (manual)"
            cv2.putText(frame, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)
            cv2.putText(frame, "Manual verification successful!", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)
            cv2.imshow("FaceNet Verification", frame)
            cv2.waitKey(1000)
            cap.release()
            cv2.destroyAllWindows()
            return True, student_info
    cap.release()
    cv2.destroyAllWindows()
    return False, student_info

def main():
    logger.info("Starting FaceNet recognition...")
    sid = QRScanner.scan_qrcode()
    if not sid:
        logger.error("No QR scanned")
        return
    engine = FaceNetEngine()
    if not os.path.exists(DATASET_PATH):
        logger.error("dataset/ not found")
        return
    centroids, id_map = build_embedding_db(DATASET_PATH, engine)
    sid_norm = normalize_sid(sid)
    if sid_norm not in centroids:
        logger.warning("Scanned student not found in DB; will still proceed with claimed ID")
    ok, info = verify_with_facenet(sid_norm, centroids, engine)
    if ok:
        CeremonyDisplay.display(info, title="FACENET CEREMONY")
    else:
        logger.info("Verification not confirmed.")

if __name__ == '__main__':
    main()
