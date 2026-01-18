# test_cam.py
import cv2
for i in range(6):
    cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
    ok = cap.isOpened()
    print(f"Index {i}: {'FOUND' if ok else 'NOT FOUND'}")
    cap.release()
