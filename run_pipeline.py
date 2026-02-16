 
"""
Run the two-stage detection pipeline:
1) Detect dirty patches on surface images (Stage-1).
2) Crop detected patches and detect bacteria (Stage-2).
3) If bacteria detected with confidence > 0.35, simulate UV disinfection:
   - Print "UV ON"
   - Show OpenCV window with overlay (red circle + "UV ON" text)
4) Otherwise, print "No bacteria found".

Usage:
    python run_pipeline.py --image path/to/test_image.jpg

Requirements:
- Trained weights for stage1 and stage2 must be available:
  runs/train_stage1/stage1_surface/weights/best.pt
  runs/train_stage2/stage2_micro/weights/best.pt
"""

import argparse
import cv2
import numpy as np
from ultralytics import YOLO

def draw_uv_overlay(image, box):
    """
    Draw red circle and 'UV ON' text overlay on image at the center of box.
    """
    x1, y1, x2, y2 = map(int, box)
    center_x = (x1 + x2) // 2
    center_y = (y1 + y2) // 2
    radius = max((x2 - x1), (y2 - y1)) // 2 + 10

    overlay = image.copy()
    # Draw semi-transparent red circle
    cv2.circle(overlay, (center_x, center_y), radius, (0, 0, 255), thickness=-1)
    alpha = 0.4
    cv2.addWeighted(overlay, alpha, image, 1 - alpha, 0, image)

    # Draw "UV ON" text in white with black outline
    font = cv2.FONT_HERSHEY_SIMPLEX
    text = "UV ON"
    font_scale = 1.2
    thickness = 3
    text_size, _ = cv2.getTextSize(text, font, font_scale, thickness)
    text_x = center_x - text_size[0] // 2
    text_y = center_y + text_size[1] // 2

    # Black outline
    cv2.putText(image, text, (text_x, text_y), font, font_scale, (0, 0, 0), thickness + 2, cv2.LINE_AA)
    # White text
    cv2.putText(image, text, (text_x, text_y), font, font_scale, (255, 255, 255), thickness, cv2.LINE_AA)

def main():
    parser = argparse.ArgumentParser(description="Two-stage dirty patch and bacteria detection pipeline")
    parser.add_argument('--image', type=str, required=True, help='Path to input surface image')
    args = parser.parse_args()

    # Load Stage-1 model (dirty patch detection)
    stage1_weights = '../runs/train_stage1/stage1_surface/weights/best.pt'
    stage1_model = YOLO(stage1_weights)

    # Load Stage-2 model (bacteria detection)
    stage2_weights = '../runs/train_stage2/stage2_micro/weights/best.pt'
    stage2_model = YOLO(stage2_weights)

    # Read input image
    img = cv2.imread(args.image)
    if img is None:
        print(f"Error: Could not read image {args.image}")
        return

    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # Stage-1 inference: detect dirty patches
    results_stage1 = stage1_model(img_rgb, imgsz=640, conf=0.25, verbose=False)

    # results_stage1 is a list of Results objects, take first (single image)
    detections_stage1 = results_stage1[0]

    if detections_stage1.boxes is None or len(detections_stage1.boxes) == 0:
        print("No dirty patches detected in Stage-1.")
        cv2.imshow("Result", img)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
        return

    bacteria_found = False

    # For each detected dirty patch, crop and run Stage-2 bacteria detection
    for box in detections_stage1.boxes.xyxy.cpu().numpy():
        x1, y1, x2, y2 = map(int, box)
        # Crop patch from original image
        patch = img_rgb[y1:y2, x1:x2]
        if patch.size == 0:
            continue

        # Stage-2 inference on patch
        results_stage2 = stage2_model(patch, imgsz=640, conf=0.25, verbose=False)
        detections_stage2 = results_stage2[0]

        # Check if any bacteria detected with confidence > 0.35
        if detections_stage2.boxes is not None and len(detections_stage2.boxes) > 0:
            confs = detections_stage2.boxes.conf.cpu().numpy()
            if any(conf >= 0.35 for conf in confs):
                bacteria_found = True
                # Simulate UV ON by drawing overlay on original image at patch location
                draw_uv_overlay(img, box)

    if bacteria_found:
        print("Bacteria detected! UV ON")
    else:
        print("No bacteria found.")

    # Show final image with overlays
    cv2.imshow("Detection Pipeline Result", img)
    print("Press any key on the image window to exit.")
    cv2.waitKey(0)
    cv2.destroyAllWindows()

if __name__ == '__main__':
    main()