import cv2
import numpy as np
import os
import csv
from datetime import datetime

# ---------- UI: Glass header ----------
def draw_glass_header(frame, fps, class_counts, model_name="YOLOv8", recording=False):
    """
    Draws a semi-transparent 'glass' header bar on frame with FPS,
    object counts (dict), model name, timestamp and recording indicator.
    """
    h, w = frame.shape[:2]
    overlay = frame.copy()

    # Header background: semi-transparent rectangle
    header_h = 60
    cv2.rectangle(overlay, (0, 0), (w, header_h), (0, 0, 0), -1)
    alpha = 0.45
    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)

    # Texts
    font = cv2.FONT_HERSHEY_SIMPLEX
    color = (255, 255, 255)

    # Left: FPS
    cv2.putText(frame, f"FPS: {int(fps)}", (16, 38), font, 0.9, color, 2)

    # Middle: class counts summary (e.g. person:2 dog:1)
    cx = 160
    text = "  ".join([f"{k}:{v}" for k, v in class_counts.items() if v > 0]) or "No objects"
    cv2.putText(frame, text, (cx, 38), font, 0.8, color, 2)

    # Right: model name and timestamp
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    right_text = f"{model_name}  {ts}"
    tw, th = cv2.getTextSize(right_text, font, 0.7, 2)[0]
    cv2.putText(frame, right_text, (w - tw - 12, 38), font, 0.7, color, 2)

    # Recording indicator (red dot)
    if recording:
        cv2.circle(frame, (w - tw - 40, 28), 8, (0, 0, 255), -1)
        cv2.putText(frame, "REC", (w - tw - 28, 34), font, 0.6, (0,0,255), 2)

    return frame

# ---------- CSV logging ----------
def ensure_output_folder(path):
    if not os.path.exists(path):
        os.makedirs(path, exist_ok=True)

def make_timestamped_filename(prefix="recorded", ext="mp4"):
    ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    return f"{prefix}_{ts}.{ext}"

def init_csv(csv_path, class_list):
    """
    Ensure csv exists with header: Time,Total,<class names...>
    """
    exists = os.path.exists(csv_path)
    if not exists:
        with open(csv_path, mode="w", newline="") as f:
            writer = csv.writer(f)
            header = ["Time", "Total"] + class_list
            writer.writerow(header)

def append_csv_row(csv_path, timestamp, counts_dict, class_list):
    """
    Appends a row with order according to class_list.
    counts_dict maps class_name -> count
    """
    row = [timestamp, sum(counts_dict.values())]
    for cls in class_list:
        row.append(counts_dict.get(cls, 0))
    with open(csv_path, mode="a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(row)

# ---------- Class counting helper ----------
def count_classes_from_results(results, names_map=None):
    """
    results: ultralytics results for single frame (results[0])
    names_map: dict mapping class_id->name (optional)
    Returns dict mapping class_name->count
    """
    counts = {}
    try:
        boxes = results.boxes
        if boxes is None or len(boxes) == 0:
            return counts
        # boxes.cls may be torch tensor; fetch values safely:
        cls_vals = None
        try:
            cls_vals = boxes.cls.cpu().numpy().astype(int)
        except Exception:
            try:
                cls_vals = boxes.cls.numpy().astype(int)
            except Exception:
                # fallback if cls is list-like
                cls_vals = [int(x) for x in boxes.cls]

        for cid in cls_vals:
            name = names_map.get(cid, str(cid)) if names_map else str(cid)
            counts[name] = counts.get(name, 0) + 1
    except Exception:
        return {}
    return counts
