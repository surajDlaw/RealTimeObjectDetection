# 🟦 Real-Time Object Detection System (YOLOv8 + OpenCV)

A full **professional-grade** computer vision project featuring:

✔ Real-time webcam detection  
✔ YOLOv8 model  
✔ FPS counter  
✔ Glass-style UI header  
✔ Automatic MP4 video recording  
✔ Automatic analytics CSV logging  
✔ Clean & modular code structure  
✔ Interview-ready + Portfolio-ready  

---

## 📸 Project Preview
Real-time object detection using your webcam with bounding boxes and confidence scores.

---

# 📁 Folder Structure
RealTimeObjectDetection/
│── models/
│ └── yolov8n.pt
│
│── output/
│ ├── recorded_2025-01-15_19-40-33.mp4
│ ├── analytics.csv
│ └── requirements.txt
│
│── src/
│ ├── detect.py
│ └── utils.py
│
│── test_cam.py
│── README.md
│── venv/
---

# 🚀 Features

### 🔹 1. Real-Time Detection  
Detects people, objects, animals, etc. using YOLOv8 in real-time.

### 🔹 2. Professional Glass UI  
FPS, model name, and object count displayed in a modern UI header.

### 🔹 3. Automatic Video Recording  
Every run generates a **timestamped MP4 file** inside `output/`.

### 🔹 4. Analytics Logging (CSV)  
Every second, the project logs:
| Timestamp | Objects | Count |
|----------|---------|-------|
| 19:40:34 | person, dog | 2 |

Saved to:
output/analytics.csv

### 🔹 5. Clean & Modular Code  
Logic split into `detect.py` + `utils.py` for maintainability.

---

# 🧠 How the System Works (Simple Explanation)

1. YOLOv8 processes each webcam frame  
2. Bounding boxes + labels are drawn  
3. FPS is calculated  
4. Glass-style UI header added  
5. MP4 video recording happens  
6. Analytics logged every second  
7. Press **Q** to quit  

---

# 🔧 Installation

### Step 1 — Clone / download the project  
git clone <your-repo-link>
cd RealTimeObjectDetection

### Step 2 — Create virtual environment  
python -m venv venv

### Step 3 — Activate  
venv\Scripts\activate

### Step 4 — Install requirements  
pip install -r output/requirements.txt

---

# ▶️ Run the Project

### Run real-time detection:
python src/detect.py

Press **Q** to exit.

### Test webcam:
python test_cam.py

---

# 📝 Output Files

### 🎥 MP4 Recordings  
Stored in `output/` as:
recorded_YYYY-MM-DD_HH-MM-SS.mp4

### 📊 Analytics CSV  
Stored at:
output/analytics.csv

---

# 🧩 Tech Stack
- Python  
- YOLOv8  
- OpenCV  
- NumPy  
- CSV logging  
- Custom UI  

---

# 🎯 Use Cases
✔ Security Cameras  
✔ Smart Homes  
✔ Customer Analytics  
✔ Attendance Systems  
✔ Portfolio Project  

---

# 🧱 Future Improvements
- Add GUI (Tkinter / PyQt)  
- Add face recognition  
- Add alerts (email/sound)  
- Multi-camera support  

---

# 📢 Author
**Suraj** — Python & Computer Vision Enthusiast  

---

# ⭐ Want Professional Add-ons?
I can generate:
- GitHub project description  
- Resume bullet points  
- LinkedIn post  
- Interview Q&A  
- UML architecture diagram  

Just ask: **“Give me everything professional.”**
