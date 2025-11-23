import cv2
from ultralytics import YOLO
import time

# --- CONFIG ---
# List of object classes YOLO should detect (names must exist in COCO dataset)
TARGET_NAMES = {'person', 'cell phone', 'mouse', 'dining table', 'table'}
CONF_THRESHOLD = 0.3        # Minimum confidence required for a detection to be accepted
MODEL_NAME = 'yolov8n.pt'   # YOLOv8 model to load (nano version)
# ----------------

def main():
    print("Loading YOLO model...")
    model = YOLO(MODEL_NAME)    # Load the YOLO model
    print("Model loaded.")

    # Retrieve list of class names known by the model
    if hasattr(model, 'model') and hasattr(model.model, 'names'):
        names = model.model.names    # Dictionary: class_id -> class_name
    else:
        # Fallback in case model doesn't provide names
        names = {i: str(i) for i in range(1000)}

    # Print a few common classes to check availability
    print("Some example classes:")
    sample = ['person', 'bicycle', 'car', 'cell phone', 'mouse', 'dining table']
    for s in sample:
        print(f" - {s} -> {'yes' if s in names.values() else 'no'}")

    # Initialize webcam capture (device 0 = default camera)
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: cannot open webcam.")
        return

    fps_time = time.time()   # Used to calculate FPS

    try:
        while True:
            ret, frame = cap.read()   # Read a frame from webcam
            if not ret:
                print("Error: cannot read frame.")
                break

            # Perform object detection on the current frame
            results = model(frame, imgsz=640, conf=CONF_THRESHOLD, verbose=False)
            r = results[0]    # Get result for this frame

            # Check if detections exist
            if hasattr(r, 'boxes') and len(r.boxes) > 0:
                for box in r.boxes:
                    xyxy = box.xyxy[0].cpu().numpy()     # Bounding box coordinates
                    conf = float(box.conf[0].cpu().numpy())   # Confidence score
                    cls_idx = int(box.cls[0].cpu().numpy())   # Class ID
                    label = model.model.names.get(cls_idx, str(cls_idx))   # Class name

                    # Only process objects we care about
                    if label in TARGET_NAMES and conf >= CONF_THRESHOLD:
                        x1, y1, x2, y2 = map(int, xyxy)

                        # Draw bounding box around the object
                        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

                        # Write the label and confidence above the box
                        text = f"{label} {conf:.2f}"
                        cv2.putText(frame, text, (x1, y1 - 10),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

                        # Print detection in console for logging
                        print(f"[{time.strftime('%H:%M:%S')}] Detected: {label} (conf={conf:.2f})")

            # Calculate and display FPS
            now = time.time()
            fps = 1.0 / (now - fps_time) if now != fps_time else 0.0
            fps_time = now
            cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

            # Display current frame with detections
            cv2.imshow("Object Detection - press q to quit", frame)

            # Stop if user presses 'q'
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    except KeyboardInterrupt:
        print("Stopped by user.")   # Handle Ctrl+C

    finally:
        # Release webcam and close window
        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
