# Face Recognition System

A computer vision project using image processing techniques for face detection and recognition. A face recognition system for graduation ceremonies with three different algorithms.

## What's Included

- Haar Cascade + LBPH recognition
- PyTorch CNN recognition  
- FaceNet recognition
- QR code scanning
- Ceremony display screen
- Student management

## Getting Started

1. Install the requirements:
```bash
pip install -r requirements.txt
```

2. Run the main program:
```bash
python gui_launcher.py
```

3. Add students and capture their faces using the GUI

## How It Works

1. Scan a QR code to get student ID
2. Camera detects and recognizes the face
3. Shows ceremony screen if verification passes

## The Three Algorithms

### Haar + LBPH
- Fast and reliable
- Good for basic recognition
- Uses traditional computer vision

### PyTorch CNN
- Higher accuracy
- Uses deep learning
- More processing power needed

### FaceNet
- Best accuracy
- Uses advanced embeddings
- Requires more resources

## Controls

- **R**: Reload/rescan (Haar system)
- **V**: Capture and verify (Haar system)
- **ESC**: Exit
- **+/-**: Adjust thresholds (Haar system)

## Files

- `gui_launcher.py` - Main GUI
- `haar_face_recognition.py` - Haar system
- `cnn_face_recognition.py` - CNN system
- `facenet_recognition.py` - FaceNet system
- `ceremony_display.py` - Ceremony screen
- `logger.py` - Message handling
- `students.csv` - Student database
- `dataset/` - Face images
- `qrcodes/` - Generated QR codes

## Training

Models train automatically when you start recognition. You can also train manually:

```bash
python train_cnn_model.py
python train_lbph_model.py
```

## Troubleshooting

**Camera not working?**
- Check if camera is being used by another program
- Try restarting the application

**Recognition not working?**
- Make sure you have good lighting
- Capture more training images
- Check that the student is in the database

**Models not loading?**
- Run the training scripts first
- Check that dataset folder has images

## Configuration

You can adjust recognition thresholds in the code:
- Confidence percentage (default: 70%)
- LBPH distance threshold (default: 70)
- CNN probability threshold (default: 0.70)

## Adding Students

1. Click "Add Student" in the GUI
2. Enter student information
3. Capture face images (20-30 photos recommended)
4. QR code is generated automatically

## Ceremony Display

All three algorithms show the same ceremony screen with:
- Student information
- Verification timestamp
- Success confirmation
- Professional appearance

## Requirements

- Python 3.7+
- OpenCV
- PyTorch
- FaceNet
- Other dependencies in requirements.txt

## Notes

- Make sure you have good lighting for face capture
- Capture images from different angles
- The system works best with clear, well-lit faces
- QR codes are generated automatically for each student

That's it! The system is ready to use for graduation ceremonies or any face recognition needs.
