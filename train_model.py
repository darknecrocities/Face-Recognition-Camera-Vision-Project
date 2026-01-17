import cv2
import numpy as np
import os

dataset_path = "dataset"
faces = []
labels = []
label_map = {}
current_label = 0

# Load face detector
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

for person in os.listdir(dataset_path):
    person_path = os.path.join(dataset_path, person)

    if not os.path.isdir(person_path):
        continue

    label_map[current_label] = person
    print(f"Training for: {person}")

    for img_name in os.listdir(person_path):
        img_path = os.path.join(person_path, img_name)
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

        if img is None:
            continue

        # Detect face
        faces_detected = face_cascade.detectMultiScale(
            img, scaleFactor=1.2, minNeighbors=5
        )

        if len(faces_detected) == 0:
            continue

        for (x, y, w, h) in faces_detected:
            face = img[y:y+h, x:x+w]
            face = cv2.resize(face, (200, 200))
            face = cv2.equalizeHist(face)

            # Original
            faces.append(face)
            labels.append(current_label)

            # Augmented versions (simulated epochs)
            flipped = cv2.flip(face, 10)
            faces.append(flipped)
            labels.append(current_label)

            brighter = cv2.convertScaleAbs(face, alpha=1.2, beta=15)
            faces.append(brighter)
            labels.append(current_label)

            darker = cv2.convertScaleAbs(face, alpha=0.8, beta=-15)
            faces.append(darker)
            labels.append(current_label)

    current_label += 1

faces = np.array(faces)
labels = np.array(labels)

print(f"Total training faces: {len(faces)}")

# Tuned LBPH parameters
model = cv2.face.LBPHFaceRecognizer_create(
    radius=2,
    neighbors=8,
    grid_x=8,
    grid_y=8
)

model.train(faces, labels)
model.save("models/face_model.xml")

np.save("models/labels.npy", label_map)

print("Training completed successfully.")
