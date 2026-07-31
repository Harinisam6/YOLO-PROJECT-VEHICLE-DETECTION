# Vehicle Detection & Counting using YOLOv8

A beginner-friendly college project that implements real-time vehicle detection, tracking, and unique counting on traffic videos using Python, OpenCV, and the Ultralytics YOLOv8 library.

---

## Objective
The objective of this project is to implement a lightweight, efficient computer vision pipeline to detect and count specific types of vehicles (cars, buses, trucks, motorcycles, and bicycles) in a traffic video stream using pre-trained weights (`yolov8n.pt`). This project serves as a baseline implementation for comparative analysis against the newer YOLO11 (YOLOv11) architecture.

---

## Libraries Used
- **Ultralytics YOLOv8**: For object detection and multi-object tracking.
- **OpenCV-Python**: For reading video files, drawing bounding boxes/overlays, displaying output frames, and saving processed videos.

---

## Installation Steps

1. **Clone or Navigate to the Project Directory**
   Ensure all files are placed in the `Vehicle_Detection_YOLOv8/` folder.

2. **Create a Virtual Environment (Optional but Recommended)**
   ```bash
   python -m venv venv
   # On Windows:
   venv\Scripts\activate
   # On macOS/Linux:
   source venv/bin/activate
   ```

3. **Install Dependencies**
   Run the following command to install the required libraries listed in `requirements.txt`:
   ```bash
   pip install -r requirements.txt
   ```

---

## How to Run the Project

1. **Add Traffic Video**
   Place your input traffic video in the project directory and name it `traffic.mp4`.
   *(Note: If the file is missing, the program will terminate gracefully with a clear error message).*

2. **Execute the Code**
   Run the main script using python:
   ```bash
   python main.py
   ```

3. **Interacting with the Application**
   - A window titled `Vehicle Detection & Counting (YOLOv8)` will appear showing the annotated frames in real-time.
   - Press the **`q`** key on your keyboard while focusing on the video window to quit early.

---

## Expected Output
- **Real-Time Display**: The application will output video frames showing:
  - Bounding boxes drawn around detected vehicles (Cars, Buses, Trucks, Motorcycles, Bicycles) with distinct colors.
  - Labels indicating the class name, confidence score, and a unique tracking ID (e.g. `Car #3 0.88`).
  - A semi-transparent overlay dashboard in the top-left corner displaying cumulative count totals for each vehicle type.
- **Saved Video File**: A processed video named `output.mp4` will be saved to the project directory containing all bounding boxes, labels, and tracking counts.

---

## Future Enhancements
1. **Line Crossing Counters**: Implement Virtual Tripwires to count vehicles only when they cross a specific line (e.g., in a particular lane).
2. **Speed Estimation**: Measure the average speed of vehicles using distance calibration and time delta calculations between frames.
3. **Heatmapping**: Create spatial density heatmaps to visualize traffic congestion zones over time.
4. **Hardware Acceleration**: Configure the script to run using CUDA (on NVIDIA GPUs) or MPS (on Apple Silicon) for faster processing.

---

## YOLOv8 vs YOLO11 Comparative Analysis

This project serves as a comparative baseline. Below is a detailed analysis of how this project maps to YOLO11 (YOLOv11) and the comparison metrics you can use for your college assignment.

### 1. How to Recreate this Project in YOLO11
Because the `ultralytics` package provides a unified API, transitioning from YOLOv8 to YOLO11 is incredibly simple and requires **only one line of code change** in `main.py`:

```diff
-        model = YOLO("yolov8n.pt")
+        model = YOLO("yolo11n.pt")
```
*Note: Ultralytics shifted the naming convention in late 2024 from `yolovX` to `yoloX` for version 11, hence the model weights file is `yolo11n.pt`.*

### 2. Comparison Points (YOLOv8 vs. YOLO11)

When compiling your comparative analysis report, you can measure and compare the following key performance indicators (KPIs) by running both versions on the same video:

| Comparison Metric | YOLOv8 (yolov8n) | YOLO11 (yolo11n) | Description |
| :--- | :--- | :--- | :--- |
| **Model Architecture** | Standard C2f blocks, SPPF. | C3k2 blocks, optimized SPPF, improved backbone. | YOLO11 introduces C3k2 (faster CSP bottleneck) which runs faster and extracts richer features. |
| **Parameters Size** | ~3.2M parameters. | ~2.6M parameters. | YOLO11n is more compact, making it lighter and faster on edge devices. |
| **Inference Latency** | Baseline speed. | Typically 10-15% faster. | Reduced floating-point operations (FLOPs) in YOLO11 result in quicker frame processing (lower ms/frame). |
| **Accuracy (mAP50-95)** | ~37.3% mAP (COCO Val). | ~38.9% mAP (COCO Val). | YOLO11 achieves higher average precision despite having fewer parameters. |
| **Confidence Scores** | Standard confidence output. | Higher & more stable scores. | YOLO11's improved feature extraction leads to less jitter in bounding boxes and higher overall confidence scores. |
| **Memory Footprint** | Low. | Extremely Low (highly optimized). | Ideal for deployment on resource-constrained platforms (Raspberry Pi, mobile devices, etc.). |
