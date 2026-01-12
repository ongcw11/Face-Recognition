import os
import sys
import glob
import json
import time
import pickle
import numpy as np
import pandas as pd
import cv2
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, TensorDataset
from torchvision import transforms
from PIL import Image
from logger import logger

def _default_status_cb(msg, typ='info'):
    if typ == 'success':
        logger.success(msg)
    elif typ == 'error':
        logger.error(msg)
    elif typ == 'warning':
        logger.warning(msg)
    else:
        logger.info(msg)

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

class FaceDataset(Dataset):
    def __init__(self, image_paths, labels, transform=None):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform
        
    def __len__(self):
        return len(self.image_paths)
        
    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        label = self.labels[idx]
        
        # Load image
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            # Fallback to PIL if OpenCV fails
            img = Image.open(img_path).convert('L')
            img = np.array(img)
        
        # Apply transforms
        if self.transform:
            img = self.transform(img)
            
        return img, label

def load_dataset_from_folder(dataset_dir='dataset', target_size=(100, 100), status_callback=_default_status_cb, allow_fallback=False):
    X = []
    y = []
    id_map = {}
    next_id = 0
    
    # If students.csv exists, use its ordering for stable numeric ids
    csv_path = 'students.csv'
    if os.path.exists(csv_path):
        try:
            df = pd.read_csv(csv_path)
            for _, row in df.iterrows():
                sid = str(row.get('student_id', '')).strip()
                if sid and sid not in id_map:
                    id_map[sid] = next_id
                    next_id += 1
        except Exception:
            pass
    
    files = sorted(glob.glob(os.path.join(dataset_dir, '*.jpg')))
    status_callback(f'Found {len(files)} images in {dataset_dir}', 'info')
    
    # Load Haar cascade for face detection
    cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
    status_callback(f'Loading face cascade from: {cascade_path}', 'info')
    
    face_cascade = cv2.CascadeClassifier(cascade_path)
    if face_cascade.empty():
        status_callback('Failed to load Haar cascade!', 'error')
        raise RuntimeError('Haar cascade not loaded')
    
    status_callback('Face cascade loaded successfully', 'info')
    
    processed_count = 0
    face_detected_count = 0
    no_face_count = 0
    error_count = 0
    
    for fp in files:
        try:
            base = os.path.basename(fp)
            if '_' in base and base.startswith('User.'):
                parts = base.split('_')
                if len(parts) >= 2:
                    sid = parts[0].replace('User.', '')
                else:
                    continue
            else:
                parts = base.split('.')
                sid = parts[1] if len(parts) > 2 else None
            if not sid:
                continue
            if sid not in id_map:
                id_map[sid] = next_id
                next_id += 1
            
            # Load image and detect face
            img = cv2.imread(fp, cv2.IMREAD_GRAYSCALE)
            if img is None:
                status_callback(f'Failed to load image: {base}', 'warn')
                error_count += 1
                continue
                
            # Try different face detection parameters if the first fails
            faces = face_cascade.detectMultiScale(img, 1.1, 5, minSize=(30, 30))
            
            # If no faces found, try more lenient parameters
            if len(faces) == 0:
                faces = face_cascade.detectMultiScale(img, 1.05, 3, minSize=(20, 20))
            
            # If still no faces, try even more lenient
            if len(faces) == 0:
                faces = face_cascade.detectMultiScale(img, 1.02, 2, minSize=(15, 15))
            
            if len(faces) > 0:
                # Use first face found
                x, y_face, w, h = faces[0]
                face_roi = img[y_face:y_face+h, x:x+w]
                # skip invalid tiny ROI
                if face_roi.shape[0] < 10 or face_roi.shape[1] < 10:
                    no_face_count += 1
                    continue
                face_roi = cv2.resize(face_roi, target_size)
                
                # For CNN, we keep the image as 2D array and normalize
                face_roi = face_roi.astype('float32') / 255.0
                
                X.append(face_roi)
                y.append(id_map[sid])
                face_detected_count += 1
                status_callback(f'Processed {base} -> ID {id_map[sid]}', 'info')
            else:
                status_callback(f'No face found in {base}', 'warn')
                no_face_count += 1
                
        except Exception as e:
            status_callback(f'Error processing {fp}: {e}', 'warn')
            error_count += 1
            continue
        
        processed_count += 1
        
        # Show progress every 10 images
        if processed_count % 10 == 0:
            status_callback(f'Progress: {processed_count}/{len(files)} images processed', 'info')
    
    status_callback(f'Processing complete:', 'info')
    status_callback(f'  - Total images: {len(files)}', 'info')
    status_callback(f'  - Processed: {processed_count}', 'info')
    status_callback(f'  - Faces detected: {face_detected_count}', 'info')
    status_callback(f'  - No face found: {no_face_count}', 'info')
    status_callback(f'  - Errors: {error_count}', 'info')
    
    if len(X) == 0 and allow_fallback:
        status_callback('No faces detected with cascade. Trying fallback approach...', 'warn')
        X = []
        y = []
        for fp in files:
            try:
                base = os.path.basename(fp)
                if '_' in base and base.startswith('User.'):
                    parts = base.split('_')
                    if len(parts) >= 2:
                        sid = parts[0].replace('User.', '')
                    else:
                        continue
                else:
                    parts = base.split('.')
                    sid = parts[1] if len(parts) > 2 else None
                if not sid or sid not in id_map:
                    continue
                img = cv2.imread(fp, cv2.IMREAD_GRAYSCALE)
                if img is None:
                    status_callback(f'Failed to load image in fallback: {base}', 'warn')
                    continue
                img_resized = cv2.resize(img, (100, 100))
                img_normalized = img_resized.astype('float32') / 255.0
                X.append(img_normalized)
                y.append(id_map[sid])
            except Exception as e:
                status_callback(f'Fallback error processing {fp}: {e}', 'warn')
                continue
        if len(X) == 0:
            raise RuntimeError('Failed to extract any images from dataset (both face detection and fallback failed).')
        status_callback(f'Fallback successful: {len(X)} images processed', 'info')
    
    X = np.array(X)
    y = np.array(y, dtype='int64')
    
    status_callback(f'Dataset loaded: X={X.shape}, y={y.shape}', 'info')
    return X, y, id_map

def train_cnn_model(status_callback=_default_status_cb, epochs=50, batch_size=32, learning_rate=0.001):
    try:
        status_callback(' CNN Face Recognition Model Training', 'info')
        status_callback('='*50, 'info')
        
        # Check if dataset exists
        dataset_path = "dataset"
        if not os.path.exists(dataset_path):
            status_callback(f"Dataset directory '{dataset_path}' not found!", "error")
            status_callback("Please ensure you have a dataset directory with images.", "info")
            return False
        
        # Load dataset
        X, y, id_map = load_dataset_from_folder(dataset_path, status_callback=status_callback, allow_fallback=False)
        
        # Prepare data for PyTorch (train directly on tensors built from cropped faces)
        status_callback('Preparing data for training...', 'info')

        X_tensor = torch.FloatTensor(X).unsqueeze(1)  # N x 1 x H x W
        # Normalize similar to inference (mean=0.5, std=0.5)
        X_tensor = (X_tensor - 0.5) / 0.5
        y_tensor = torch.LongTensor(y)

        # Stratified split using sklearn
        from sklearn.model_selection import train_test_split
        X_train, X_val, y_train, y_val = train_test_split(
            X_tensor, y_tensor, test_size=0.2, stratify=y_tensor.numpy(), random_state=42
        )

        status_callback(f'Training samples: {len(X_train)}, Validation samples: {len(X_val)}', 'info')

        # Initialize model
        num_classes = len(set(y))
        model = SimpleCNN(num_classes)
        status_callback(f'Model initialized with {num_classes} classes', 'info')
        
        # Setup training
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model = model.to(device)
        status_callback(f'Using device: {device}', 'info')
        
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=learning_rate)
        scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=15, gamma=0.1)
        
        # Wrap tensors directly; ensures alignment and avoids reloading/misalignment
        train_ds = TensorDataset(X_train, y_train)
        val_ds = TensorDataset(X_val, y_val)
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True)
        val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)

        # Training loop
        status_callback('Starting training...', 'info')
        best_val_acc = 0.0
        for epoch in range(epochs):
            model.train()
            running_loss = 0.0
            correct = 0
            total = 0
            for imgs, labels in train_loader:
                imgs = imgs.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)
                optimizer.zero_grad()
                outputs = model(imgs)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
                running_loss += loss.item() * imgs.size(0)
                _, predicted = outputs.max(1)
                correct += predicted.eq(labels).sum().item()
                total += labels.size(0)
            scheduler.step()
            train_acc = correct / max(1, total)
            avg_loss = running_loss / max(1, len(train_ds))

            # Validation
            model.eval()
            val_correct = 0
            val_total = 0
            with torch.no_grad():
                for imgs, labels in val_loader:
                    imgs = imgs.to(device, non_blocking=True)
                    labels = labels.to(device, non_blocking=True)
                    outputs = model(imgs)
                    _, predicted = outputs.max(1)
                    val_correct += predicted.eq(labels).sum().item()
                    val_total += labels.size(0)
            val_acc = val_correct / max(1, val_total)
            status_callback(f'Epoch [{epoch+1}/{epochs}] | Loss: {avg_loss:.4f} | Train Acc: {train_acc:.2%} | Val Acc: {val_acc:.2%}', 'info')

            # Save best model
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                torch.save(model.state_dict(), 'cnn_face_model.pth')
                try:
                    import json
                    with open('cnn_id_map.json', 'w') as f:
                        json.dump(id_map, f)
                except Exception:
                    pass
        
        # Save the trained model
        model_path = 'cnn_face_model.pth'
        torch.save(model.state_dict(), model_path)
        
        # Save the ID mapping and features
        model_data = {
            'model_state': model.state_dict(),
            'id_map': id_map,
            'num_classes': num_classes,
            'input_size': (100, 100),
            'timestamp': time.time()
        }
        
        info_path = 'cnn_model_info.pkl'
        with open(info_path, 'wb') as f:
            pickle.dump(model_data, f)
        try:
            import json
            with open('cnn_id_map.json', 'w') as f:
                json.dump(id_map, f)
        except Exception:
            pass
        
        status_callback(f' CNN Model Training Completed!', 'success')
        status_callback(f'Model saved to: {model_path}', 'success')
        status_callback(f'Model info saved to: {info_path}', 'success')
        status_callback(f'Training samples: {len(X_train)}', 'info')
        status_callback(f'Validation samples: {len(X_val)}', 'info')
        status_callback(f'Classes: {num_classes}', 'info')
        status_callback(f'Best Val Acc: {best_val_acc*100:.2f}%', 'info')
        
        return True
        
    except Exception as e:
        status_callback(f'Training failed with exception: {e}', 'error')
        return False

def evaluate_cnn_model(status_callback=_default_status_cb):
    try:
        if not os.path.exists('cnn_face_model.pth') or not os.path.exists('cnn_model_info.pkl'):
            status_callback('Saved CNN model not found. Train first.', 'error')
            return False
        X, y, id_map = load_dataset_from_folder('dataset', status_callback=status_callback)
        if len(X) == 0:
            status_callback('No data available for evaluation.', 'error')
            return False
        # tensors
        X_tensor = torch.FloatTensor(X).unsqueeze(1)
        y_tensor = torch.LongTensor(y)
        # split
        split_idx = int(0.8 * len(X_tensor))
        X_train, X_val = X_tensor[:split_idx], X_tensor[split_idx:]
        y_train, y_val = y_tensor[:split_idx], y_tensor[split_idx:]
        num_classes = len(set(y))
        # load model
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model = SimpleCNN(num_classes)
        with open('cnn_model_info.pkl', 'rb') as f:
            info = pickle.load(f)
        state = torch.load('cnn_face_model.pth', map_location=device)
        model.load_state_dict(state)
        model.eval()
        model.to(device)
        # eval
        with torch.no_grad():
            logits = model(X_val.to(device))
            preds = torch.argmax(logits, dim=1).cpu()
        correct = (preds == y_val).sum().item()
        total = y_val.shape[0]
        acc = correct / max(1, total)
        status_callback(f'Validation accuracy: {acc*100:.2f}% ({correct}/{total})', 'success')
        return True
    except Exception as e:
        status_callback(f'Evaluation failed: {e}', 'error')
        return False

if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'eval':
        evaluate_cnn_model()
    else:
        train_cnn_model()
