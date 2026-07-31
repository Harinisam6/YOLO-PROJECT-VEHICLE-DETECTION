import os
import sys
import cv2
from ultralytics import YOLO

def main():
    # 1. Check if the input video file exists
    video_path = "traffic.mp4"
    if not os.path.exists(video_path):
        print(f"Error: The video file '{video_path}' was not found in the current directory.")
        print("Please place your traffic video file here and rename it to 'traffic.mp4'.")
        sys.exit(1)

    # 2. Load the pretrained YOLOv8 nano model
    # The 'yolov8n.pt' weights will be downloaded automatically if not already present.
    try:
        model = YOLO("yolov8n.pt")
    except Exception as e:
        print(f"Error loading YOLOv8 model: {e}")
        sys.exit(1)

    # 3. Open the video file for reading
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Could not open the video file '{video_path}'.")
        sys.exit(1)

    # 4. Retrieve video properties for saving the output
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    
    # 5. Initialize the VideoWriter to save processed video as output.mp4
    output_path = "output.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    # 6. Define vehicle classes of interest from the COCO dataset
    # 1: Bicycle, 2: Car, 3: Motorcycle, 5: Bus, 7: Truck
    VEHICLE_CLASSES = {
        1: "Bicycle",
        2: "Car",
        3: "Motorcycle",
        5: "Bus",
        7: "Truck"
    }

    # Assign distinct BGR colors for each vehicle class for visual clarity
    class_colors = {
        1: (255, 0, 255),  # Bicycle: Magenta
        2: (0, 255, 0),    # Car: Green
        3: (255, 255, 0),  # Motorcycle: Cyan
        5: (0, 0, 255),    # Bus: Red
        7: (0, 165, 255)   # Truck: Orange
    }

    # Dictionary to keep track of seen tracking IDs for each vehicle class
    seen_vehicles = {class_id: set() for class_id in VEHICLE_CLASSES}

    print("Processing video... Press 'q' in the display window to exit early.")

    while True:
        # Read the next frame from the video
        ret, frame = cap.read()
        if not ret:
            # End of video file
            break

        # 7. Run YOLOv8 built-in tracker on the frame
        # persist=True ensures tracking IDs are maintained across frames.
        # verbose=False suppresses console output spam.
        results = model.track(frame, persist=True, verbose=False)
        
        # Get bounding boxes from the tracking results
        boxes = results[0].boxes
        
        if boxes is not None:
            # Extract coordinates, confidence scores, class IDs, and tracking IDs
            xyxys = boxes.xyxy.cpu().tolist()
            confs = boxes.conf.cpu().tolist()  
            class_ids = boxes.cls.int().cpu().tolist()
            
            # Use tracking IDs if available, else fallback to None
            track_ids = boxes.id.int().cpu().tolist() if boxes.id is not None else [None] * len(class_ids)

            # Loop through all detected objects in this frame
            for track_id, class_id, xyxy, conf in zip(track_ids, class_ids, xyxys, confs):
                # Filter to only process target vehicle classes
                if class_id in VEHICLE_CLASSES:
                    # Register unique vehicle track IDs for counting
                    if track_id is not None:
                        seen_vehicles[class_id].add(track_id)

                    # Get coordinates of the bounding box
                    x1, y1, x2, y2 = map(int, xyxy)
                    color = class_colors[class_id]

                    # Draw the bounding box around the vehicle
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

                    # Build text label with Class Name and Confidence
                    label_id = f" #{track_id}" if track_id is not None else ""
                    label_text = f"{VEHICLE_CLASSES[class_id]}{label_id} {conf:.2f}"
                    
                    # Draw text label background (for readability)
                    label_size, base_line = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                    y1_label = max(y1, label_size[1] + 10)
                    cv2.rectangle(frame, (x1, y1_label - label_size[1] - 5), (x1 + label_size[0], y1_label + base_line - 5), color, -1)
                    
                    # Draw text label in white over the background
                    cv2.putText(frame, label_text, (x1, y1_label - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

        # 8. No counts bar — bounding boxes and class labels are sufficient

        # 9. Save the annotated frame to output.mp4
        out.write(frame)

        # 10. Display the frame to the user
        cv2.imshow("Vehicle Detection & Counting (YOLOv8)", frame)

        # 11. Exit loop if 'q' key is pressed
        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("Processing stopped early by user.")
            break

    # Clean up and release resources
    cap.release()
    out.release()
    cv2.destroyAllWindows()
    print(f"Success! Processed video saved as '{output_path}'.")

if __name__ == "__main__":
    main()