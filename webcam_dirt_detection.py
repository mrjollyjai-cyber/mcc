import cv2
import numpy as np
import os
from ultralytics import YOLO

def main():
    # Path to your trained Stage-1 weights
    script_dir = os.path.dirname(os.path.abspath(__file__))
    weights_path = os.path.join(script_dir, '..', 'runs', 'train_stage1', 'stage1_surface', 'weights', 'best.pt')

    # Load Stage-1 model
    model = YOLO(weights_path)

    # Change this index if your phone webcam (e.g., DroidCam) is not default webcam
    webcam_index = 0  # try 1 or 2 if 0 doesn't work

    cap = cv2.VideoCapture(webcam_index)
    if not cap.isOpened():
        print(f"Error: Could not open webcam with index {webcam_index}.")
        return

    print("Starting webcam dirt detection. Press 'q' to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame")
            break

        # Convert BGR to RGB for YOLO model
        img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Run inference
        results = model(img_rgb, imgsz=640, conf=0.25, verbose=False)
        detections = results[0]

        # Check if any detections
        if detections.boxes is not None and len(detections.boxes) > 0:
            for box, conf in zip(detections.boxes.xyxy.cpu().numpy(),
                                 detections.boxes.conf.cpu().numpy()):
                x1, y1, x2, y2 = map(int, box)
                label = f"dirty {conf:.2f}"

                # Draw bounding box
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                # Put label text above box
                cv2.putText(frame, label, (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

            print("Dirt detected in frame!")
        else:
            print("No dirt detected.")

        # Show the frame with detections
        cv2.imshow("Webcam Dirt Detection", frame)

        # Exit on pressing 'q'
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    main()
