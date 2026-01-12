import cv2
import os
import numpy as np
import json
from PIL import Image
import re
from logger import logger


DATASET_PATH = "dataset"  
MODEL_PATH = "trainer.yml"
LABEL_MAP_PATH = "label_map.json"

def extract_student_id_from_filename(filename):
    match = re.match(r'User\.(\w+)_\d+\.jpg', filename)
    if match:
        return match.group(1)
    
    match = re.match(r'User\.(\w+)\.', filename)
    if match:
        return match.group(1)
    return None

def train_lbph(status_callback=None):
    
    def log_message(msg, msg_type='info'):
        if status_callback:
            status_callback(msg, msg_type)
        else:
            if msg_type == 'error':
                logger.error(msg)
            elif msg_type == 'warning':
                logger.warning(msg)
            elif msg_type == 'success':
                logger.success(msg)
            else:
                logger.info(msg)
    
    log_message("Starting LBPH training...")
    
    # Check if dataset exists
    if not os.path.exists(DATASET_PATH):
        log_message(f"Dataset folder '{DATASET_PATH}' not found!", 'error')
        log_message("Please create the dataset folder with face images first.", 'error')
        return False
    
    # Initialize recognizer and detector
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    
    if detector.empty():
        log_message("Haar cascade classifier not found!", 'error')
        return False
    
    faces = []
    labels = []
    id_map = {}
    next_label = 1
    
    log_message("Scanning dataset images...")
    
    # Get all image files
    image_files = [f for f in os.listdir(DATASET_PATH) 
                   if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    
    if not image_files:
        log_message("No image files found in dataset folder!", 'error')
        return False
    
    # Process each image file
    for image_file in image_files:
        student_id = extract_student_id_from_filename(image_file)
        
        if not student_id:
            log_message(f"Could not extract student ID from {image_file}", 'warning')
            continue
            
        # Create label mapping
        if student_id not in id_map:
            id_map[student_id] = next_label
            next_label += 1
        
        label = id_map[student_id]
        img_path = os.path.join(DATASET_PATH, image_file)
        
        try:
            # Load and convert to grayscale
            img = Image.open(img_path).convert("L")  # grayscale
            img_np = np.array(img, "uint8")
            
            # Try different face detection parameters for better detection
            detected_faces = detector.detectMultiScale(img_np, 1.1, 3, minSize=(30, 30))
            
            if len(detected_faces) == 0:
                # Try more lenient parameters
                detected_faces = detector.detectMultiScale(img_np, 1.05, 2, minSize=(20, 20))
            
            if len(detected_faces) == 0:
                # Try even more lenient parameters
                detected_faces = detector.detectMultiScale(img_np, 1.02, 1, minSize=(15, 15))
            
            if len(detected_faces) == 0:
                log_message(f"No face detected in {image_file}", 'warning')
                continue
            
            for (x, y, w, h) in detected_faces:
                # Extract face ROI and resize to standard size
                face_roi = img_np[y:y+h, x:x+w]
                face_roi = cv2.resize(face_roi, (150, 150))  # Larger size for better recognition
                
                # Apply histogram equalization for better contrast
                face_roi = cv2.equalizeHist(face_roi)
                
                # Ensure the face ROI is valid
                if face_roi.shape[0] > 0 and face_roi.shape[1] > 0:
                    faces.append(face_roi)
                    labels.append(label)
                
        except Exception as e:
            log_message(f"Could not process {image_file}: {e}", 'warning')
            continue
    
    if not faces:
        log_message("No faces found in dataset!", 'error')
        return False
    
    log_message(f"Training Summary: {len(faces)} faces, {len(set(labels))} labels, {len(id_map)} students")
    
    # Show student mapping
    for student_id, label in id_map.items():
        count = labels.count(label)
        log_message(f"  {student_id} → Label {label} ({count} faces)")
    
    # Convert to numpy arrays with proper data type
    faces_array = np.array(faces, dtype=np.uint8)
    labels_array = np.array(labels, dtype=np.int32)
    
    log_message("Training LBPH recognizer...")
    
    try:
        # Train recognizer
        recognizer.train(faces_array, labels_array)
        
        # Save model
        recognizer.save(MODEL_PATH)
        log_message(f"Model saved to {MODEL_PATH}", 'success')
        
        # Save label map
        with open(LABEL_MAP_PATH, "w") as f:
            json.dump(id_map, f, indent=2)
        log_message(f"Label map saved to {LABEL_MAP_PATH}", 'success')
        
        # Save pickle version for compatibility
        import pickle
        with open("id_map.pkl", "wb") as f:
            pickle.dump(id_map, f)
        log_message(f"Pickle map saved to id_map.pkl", 'success')
        
        log_message("Training complete!", 'success')
        log_message(f"Model: {MODEL_PATH}")
        log_message(f"Label Map: {LABEL_MAP_PATH}")
        log_message(f"Students: {len(id_map)}")
        
        return True
        
    except Exception as e:
        log_message(f"Error during training: {e}", 'error')
        return False

def verify_training():
    logger.info("Verifying training results...")
    
    # Check if files exist
    if not os.path.exists(MODEL_PATH):
        logger.error(f"Model file not found: {MODEL_PATH}")
        return False
    
    if not os.path.exists(LABEL_MAP_PATH):
        logger.error(f"Label map not found: {LABEL_MAP_PATH}")
        return False
    
    # Try to load the model
    try:
        recognizer = cv2.face.LBPHFaceRecognizer_create()
        recognizer.read(MODEL_PATH)
        logger.success("Model loaded successfully")
    except Exception as e:
        logger.error(f"Error loading model: {e}")
        return False
    
    # Load and display label map
    try:
        with open(LABEL_MAP_PATH, "r") as f:
            id_map = json.load(f)
        logger.success(f"Label map loaded: {len(id_map)} students")
        for student_id, label in id_map.items():
            logger.info(f"  {student_id} → Label {label}")
    except Exception as e:
        logger.error(f"Error loading label map: {e}")
        return False
    
    return True

if __name__ == "__main__":
    logger.info("LBPH Face Recognition Training")
    
    # Run training
    success = train_lbph()
    
    if success:
        # Verify results
        verify_training()
        logger.success("Ready to use! Run your recognition script now.")
    else:
        logger.error("Training failed! Please check the errors above.")
