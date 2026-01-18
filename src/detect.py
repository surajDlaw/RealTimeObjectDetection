import os
import sys
from datetime import datetime
import time
import cv2
import numpy as np
from ultralytics import YOLO

sys.path.append(os.path.dirname(__file__))
from utils import (
    draw_glass_header,
    ensure_output_folder,
    make_timestamped_filename,
    init_csv,
    append_csv_row,
    count_classes_from_results,
)

MODEL_PATH = "../models/yolov8n.pt"
CAM_INDEX = 1
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
MODEL_NAME = "YOLOv8n"
RECORD = True
OUTPUT_DIR = "../output"
CSV_PATH = os.path.join(OUTPUT_DIR, "analytics.csv")
RECORD_FPS = 20
CLASS_FILTER = None

def main():
    ensure_output_folder(OUTPUT_DIR)

    print("Loading model...")
    model = YOLO("models/yolov8n.pt")

    if CLASS_FILTER is not None:# we ca napply filter here that only detect spcific object ( CLASS_FILTER = [0,16])
        model.classes = CLASS_FILTER

    cap = cv2.VideoCapture(CAM_INDEX, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

    print("Camera opened:", cap.isOpened())
    if not cap.isOpened():
        print("ERROR: Camera not found.")
        return

    out = None
    recording_filename = None
    if RECORD:
        recording_filename = os.path.join(OUTPUT_DIR, make_timestamped_filename("recorded", "mp4"))
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        out = cv2.VideoWriter(recording_filename, fourcc, RECORD_FPS, (FRAME_WIDTH, FRAME_HEIGHT))
        if not out.isOpened():
            print("ERROR: Could not open writer.")
            out = None
        else:
            print("Recording to:", recording_filename)

    names_map = model.names
    class_list = [names_map[i] for i in sorted(names_map)]
    init_csv(CSV_PATH, class_list)

    prev_time = time.time()
    last_csv_time = time.time()

    window_name = "Professional Real-Time Detection"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, 900, 600)

    print("Press 'q' to quit")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        results = model(
        frame,
        conf=0.30,     # detect more objects
        iou=0.45,      # better overlap handling
        imgsz=960      # analyze higher-resolution image
)

        annotated = results[0].plot()
        annotated = annotated.astype("uint8")

        class_counts = count_classes_from_results(results[0], names_map)

        curr_time = time.time()
        fps = 1 / (curr_time - prev_time)
        prev_time = curr_time

        annotated = draw_glass_header(annotated, fps, class_counts, MODEL_NAME, recording=(out is not None))

        cv2.imshow(window_name, annotated)

        if out is not None:
            out.write(cv2.resize(annotated, (FRAME_WIDTH, FRAME_HEIGHT)))

        if time.time() - last_csv_time >= 1:
            ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            append_csv_row(CSV_PATH, ts, class_counts, class_list)
            last_csv_time = time.time()

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    if out:
        out.release()
    cv2.destroyAllWindows()
    print("Finished. Saved:", recording_filename)

if __name__ == "__main__":
    main()
