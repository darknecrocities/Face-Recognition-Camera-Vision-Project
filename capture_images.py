import cv2
import os

name = input("Enter name: ")
path = f"dataset/{name}"
os.makedirs(path, exist_ok=True)

cap = cv2.VideoCapture(0)
count = 0

while True:
    ret, frame = cap.read()
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    cv2.imshow("Capture - Press C", gray)
    key = cv2.waitKey(1)

    if key == ord('c'):
        cv2.imwrite(f"{path}/{count}.jpg", gray)
        print("Saved image", count)
        count += 1

    if key == ord('q') or count == 20:
        break

cap.release()
cv2.destroyAllWindows()
