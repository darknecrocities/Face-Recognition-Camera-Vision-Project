# MLA1 - Face Recognition Camera Vision Project

## Project Overview
This project is a **Camera Vision Facial Recognition System** developed in Python using OpenCV. The system can **recognize faces of students from your group** using a live webcam. It was developed as part of a **Midterm Lab Hands-on Activity (MLA1)**.

The project consists of four tasks distributed among group members:

1. **Student 1:** Connects the webcam for live detection.
2. **Student 2:** Captures images of each group member for training.
3. **Student 3:** Trains the model using captured images and augmentation techniques.
4. **Student 4:** Consolidates all tasks into a single main application.

---

## Features
- Capture face images using a webcam.
- Train a **Local Binary Pattern Histogram (LBPH) Face Recognizer**.
- Data augmentation for better recognition (flipping, brightness adjustments).
- Live face recognition with display of student names.
- Handles multiple students in one session.

---

## Project Structure

```
MLA1/
│
├── venv/                     # Python virtual environment
├── dataset/                  # Captured images for each student
│   ├── student1/
│   ├── student2/
│   └── ...
├── models/                   # Trained model and labels
│   ├── face_model.xml
│   └── labels.npy
├── capture_images.py         # Image capture script
├── train_model.py            # Model training script
├── live_recognition.py       # Live detection script
├── main_app.py               # Consolidated main application
├── requirements.txt          # Python dependencies
└── MLA1.pdf                  # Screenshots and documentation
```

---

## Requirements

- Python 3.x
- OpenCV (opencv-python, opencv-contrib-python)
- NumPy

Install dependencies using:

```bash
pip install -r requirements.txt
```

---

## How to Run the Project

### 1. Activate Virtual Environment
```bash
# macOS/Linux
source venv/bin/activate

# Windows
venv\Scripts\activate
```

### 2. Capture Images (Student 2)
```bash
python capture_images.py
```
- Enter the name of the student.
- Press `C` to capture an image.
- Capture 10–20 images per person.
- Press `Q` to quit.

### 3. Train the Model (Student 3)
```bash
python train_model.py
```
- Detects faces in the dataset.
- Applies **augmentation** (flipping, brightness changes).
- Trains the LBPH model and saves:
  - `models/face_model.xml`
  - `models/labels.npy`

### 4. Live Face Recognition (Student 1)
```bash
python live_recognition.py
```
- Detects faces using the webcam.
- Recognizes trained students.
- Displays name above the detected face.
- Press `Q` to quit.

### 5. Main App (Student 4)
```bash
python main_app.py
```
- Menu to select: Capture Images, Train, or Live Detection.

---

## Notes for Accuracy
- Ensure **good lighting** and a **clear view of the face**.
- Faces should be **centered and occupy 60–70% of the frame**.
- Data augmentation improves recognition performance.
- Adjust confidence threshold in `live_recognition.py` if needed:
```python
name = labels[label] if confidence < 120 else "Unknown"
```

---

## Documentation
- Screenshots of each step should be included in `MLA1.pdf`:
  - Image Capture
  - Model Training
  - Live Detection

- All files should be submitted in a zip: `MLA1.zip`
  - Includes python scripts, images, trained models, and PDF.

---

## Authors / Group Members
- Arron Kian Parejas
- Jian Kalel Marquez
- Jenica Sarah Tongol
- Graciella Mhervie Jimenez

---

## References
- OpenCV Documentation: https://docs.opencv.org/
- LBPH Face Recognizer: https://docs.opencv.org/4.x/dc/dc3/tutorial_py_face_detection.html
- Haar Cascade Classifier: https://github.com/opencv/opencv/tree/master/data/haarcascades