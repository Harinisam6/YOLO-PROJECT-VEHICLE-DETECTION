import os
import sys
import cv2
import math
import json
import threading
from collections import defaultdict, deque
from flask import Flask, render_template, request, Response, redirect, url_for, send_from_directory, jsonify
from werkzeug.utils import secure_filename
from ultralytics import YOLO
import easyocr
import string

# ─────────────────────────────────────────────
# Flask App Setup
# ─────────────────────────────────────────────
app = Flask(__name__)

UPLOAD_FOLDER = 'uploads'
STATIC_FOLDER = 'static'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['STATIC_FOLDER'] = STATIC_FOLDER
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(STATIC_FOLDER, exist_ok=True)

# Active video path (default: traffic.mp4)
active_video_path = "traffic.mp4"

# ─────────────────────────────────────────────
# YOLOv8 Model
# ─────────────────────────────────────────────
try:
    model = YOLO("yolov8n.pt")
except Exception as e:
    print(f"Error loading models: {e}")
    sys.exit(1)

# Initialize EasyOCR Reader (English)
try:
    reader = easyocr.Reader(['en'], gpu=False) # Set gpu=True if CUDA is available
except Exception as e:
    print(f"Error loading EasyOCR: {e}")
    reader = None


# ─────────────────────────────────────────────
# Vehicle Classes & Colors (COCO dataset IDs)
# ─────────────────────────────────────────────
VEHICLE_CLASSES = {
    1: "Bicycle",
    2: "Car",
    3: "Motorcycle",
    5: "Bus",
    7: "Truck"
}

# BGR colors for OpenCV bounding boxes
CLASS_COLORS = {
    1: (255, 0, 255),   # Bicycle: Magenta
    2: (0, 255, 0),     # Car: Green
    3: (255, 255, 0),   # Motorcycle: Cyan
    5: (0, 0, 255),     # Bus: Red
    7: (0, 165, 255)    # Truck: Orange
}

# ─────────────────────────────────────────────
# Speed Estimation Config
# ─────────────────────────────────────────────
# Calibration constant: real-world meters represented by 1 pixel.
# This depends on camera height, angle and zoom. Tune this value
# for your specific video to get accurate results.
PIXELS_PER_METER = 8.0        # pixels that equal 1 meter (adjust per camera)
SPEED_SMOOTHING_FRAMES = 10   # number of frames to average speed over

# ─────────────────────────────────────────────
# Shared Live Stats (thread-safe via lock)
# ─────────────────────────────────────────────
stats_lock = threading.Lock()
live_stats = {
    "counts": {name: 0 for name in VEHICLE_CLASSES.values()},
    "speeds": {name: 0.0 for name in VEHICLE_CLASSES.values()},
    "plates": [], # List of dicts: {'id': track_id, 'text': plate_text, 'class': class_name}
    "active": False
}

# ─────────────────────────────────────────────
# Video Stream Generator
# ─────────────────────────────────────────────
def generate_video_stream(video_path):
    """
    Reads frames from a video, runs YOLOv8 tracking, estimates vehicle speed,
    annotates the frame, saves to output.mp4, and streams as MJPEG.
    """
    global live_stats

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Could not open video file '{video_path}'")
        return

    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps    = cap.get(cv2.CAP_PROP_FPS) or 25.0

    # Output video writer
    output_path = os.path.join(STATIC_FOLDER, "output.mp4")
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    # Per-vehicle tracking state
    seen_ids      = {cid: set()              for cid in VEHICLE_CLASSES}   # unique IDs seen
    prev_pos      = {}                                                       # last centroid per track_id
    speed_history = defaultdict(lambda: deque(maxlen=SPEED_SMOOTHING_FRAMES))  # rolling speed buffer
    speed_display = {}  # last smoothed speed per track_id (km/h)
    class_of_id   = {}  # which class each track_id belongs to
    plate_texts   = {}  # stored license plate text per track_id


    # Running speed accumulators for live stats
    class_speed_sum   = defaultdict(float)
    class_speed_count = defaultdict(int)

    with stats_lock:
        live_stats["active"] = True
        live_stats["counts"] = {name: 0 for name in VEHICLE_CLASSES.values()}
        live_stats["speeds"] = {name: 0.0 for name in VEHICLE_CLASSES.values()}
        live_stats["plates"] = []

    try:
        while cap.isOpened():
            success, frame = cap.read()
            if not success:
                break

            # ── YOLOv8 tracking ──────────────────────────────────────────
            results  = model.track(frame, persist=True, verbose=False)
            boxes    = results[0].boxes

            if boxes is not None:
                xyxys     = boxes.xyxy.cpu().tolist()
                confs     = boxes.conf.cpu().tolist()
                class_ids = boxes.cls.int().cpu().tolist()
                track_ids = (boxes.id.int().cpu().tolist()
                             if boxes.id is not None
                             else [None] * len(class_ids))

                for track_id, class_id, xyxy, conf in zip(track_ids, class_ids, xyxys, confs):
                    if class_id not in VEHICLE_CLASSES:
                        continue

                    # Register unique vehicle
                    if track_id is not None:
                        seen_ids[class_id].add(track_id)
                        class_of_id[track_id] = class_id

                    # ── Speed estimation ─────────────────────────────────
                    x1, y1, x2, y2 = map(int, xyxy)
                    cx = (x1 + x2) // 2   # centroid X
                    cy = (y1 + y2) // 2   # centroid Y

                    speed_kmh = 0.0
                    if track_id is not None and track_id in prev_pos:
                        px, py = prev_pos[track_id]
                        pixel_dist = math.sqrt((cx - px) ** 2 + (cy - py) ** 2)
                        # Convert pixel distance → meters → m/s → km/h
                        meters_per_frame = pixel_dist / PIXELS_PER_METER
                        speed_ms  = meters_per_frame * fps
                        speed_kmh = speed_ms * 3.6

                        speed_history[track_id].append(speed_kmh)

                    if track_id is not None:
                        prev_pos[track_id] = (cx, cy)

                    # Smoothed speed
                    if track_id in speed_history and speed_history[track_id]:
                        smoothed = sum(speed_history[track_id]) / len(speed_history[track_id])
                        speed_display[track_id] = smoothed
                        # Update class speed accumulators
                        class_speed_sum[class_id]   += smoothed
                        class_speed_count[class_id] += 1

                    # ── License Plate Recognition ────────────────────────
                    # To avoid lag, only run OCR once per vehicle (if not already found)
                    if track_id is not None and track_id not in plate_texts:
                        # Crop the vehicle from the frame
                        vehicle_crop = frame[y1:y2, x1:x2]
                        if vehicle_crop.size > 0:
                            # Plates are usually in the bottom 40% of the vehicle
                            h, w = vehicle_crop.shape[:2]
                            plate_crop = vehicle_crop[int(h*0.6):h, 0:w]
                            
                            if plate_crop.size > 0 and reader is not None:
                                # Convert to grayscale for better OCR
                                gray_plate = cv2.cvtColor(plate_crop, cv2.COLOR_BGR2GRAY)
                                ocr_results = reader.readtext(gray_plate)
                                
                                if ocr_results:
                                    # Extract the text with highest confidence
                                    plate_text = ocr_results[0][1].upper()
                                    # Filter out non-alphanumeric characters
                                    allowed_chars = set(string.ascii_uppercase + string.digits)
                                    plate_text = ''.join(c for c in plate_text if c in allowed_chars)
                                    
                                    if len(plate_text) >= 4: # Minimal valid plate length
                                        plate_texts[track_id] = plate_text
                                        # Send to live stats
                                        with stats_lock:
                                            # Keep only the 5 most recent plates
                                            live_stats["plates"].insert(0, {
                                                'id': track_id, 
                                                'text': plate_text, 
                                                'class': VEHICLE_CLASSES[class_id],
                                                'speed': round(speed_display.get(track_id, 0), 1)
                                            })
                                            live_stats["plates"] = live_stats["plates"][:5]

                    # ── Draw bounding box ────────────────────────────────
                    color = CLASS_COLORS[class_id]
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

                    # Build label: ClassName #ID  conf  speed  [PLATE]
                    id_str    = f" #{track_id}" if track_id is not None else ""
                    spd_str   = f"  {speed_display.get(track_id, 0):.0f} km/h" if track_id in speed_display else ""
                    plt_str   = f"  [{plate_texts[track_id]}]" if track_id in plate_texts else ""
                    label     = f"{VEHICLE_CLASSES[class_id]}{id_str}  {conf:.2f}{spd_str}{plt_str}"


                    lsize, baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
                    ly = max(y1, lsize[1] + 8)
                    cv2.rectangle(frame, (x1, ly - lsize[1] - 4),
                                         (x1 + lsize[0], ly + baseline - 4), color, -1)
                    cv2.putText(frame, label, (x1, ly - 4),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)

            # ── Update shared live stats ──────────────────────────────────
            with stats_lock:
                for cid, name in VEHICLE_CLASSES.items():
                    live_stats["counts"][name] = len(seen_ids[cid])
                    if class_speed_count[cid] > 0:
                        live_stats["speeds"][name] = round(
                            class_speed_sum[cid] / class_speed_count[cid], 1)

            # Write & stream frame
            out.write(frame)
            ret, buf = cv2.imencode('.jpg', frame)
            if not ret:
                continue
            yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n'
                   + buf.tobytes() + b'\r\n')

    except GeneratorExit:
        pass
    finally:
        cap.release()
        out.release()
        with stats_lock:
            live_stats["active"] = False
        print("Stream ended. Resources released.")


# ─────────────────────────────────────────────
# Flask Routes
# ─────────────────────────────────────────────
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload_file():
    global active_video_path
    if 'file' not in request.files:
        return redirect(url_for('index'))
    file = request.files['file']
    if file.filename == '':
        return redirect(url_for('index'))
    filename  = secure_filename(file.filename)
    save_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(save_path)
    active_video_path = save_path
    return redirect(url_for('index', uploaded='true'))

@app.route('/video_feed')
def video_feed():
    return Response(generate_video_stream(active_video_path),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/stats')
def stats():
    """JSON endpoint polled by the frontend every second for live statistics."""
    with stats_lock:
        return jsonify(live_stats)

@app.route('/download')
def download_file():
    return send_from_directory(app.config['STATIC_FOLDER'],
                                "output.mp4", as_attachment=True)

if __name__ == '__main__':
    app.run(debug=True, host='127.0.0.1', port=5000)
