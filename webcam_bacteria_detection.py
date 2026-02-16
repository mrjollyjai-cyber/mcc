import cv2
from ultralytics import YOLO
import requests
import time

def send_esp32_command(endpoint):
    """Send HTTP GET to ESP32 /on or /off with error handling"""
    esp32_url = f"http://192.168.212.185{endpoint}"  
    try:
        response = requests.get(esp32_url, timeout=2)  
        if response.status_code == 200:
            print(f" ESP32 Command Sent: {response.text.strip()}")
        else:
            print(f" ESP32 Command Failed: HTTP {response.status_code}")
    except requests.exceptions.RequestException as e:
        print(f" Failed to reach ESP32: {e}")

def main():
    model = YOLO(r'D:\jeeva\project sterilysense\bacteria_two_stage\runs\train_stage2\stage2_micro\weights\best.pt')

    cap = cv2.VideoCapture(2)
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return
    print("Starting webcam bacteria detection with ESP32 LED control. Press 'q' to quit.")
    print(" Point at bacteria sample to trigger LED ON (turns OFF after 5s clean).")

    light_on = False
    last_detection_time = 0
    NO_DETECTION_TIMEOUT = 5  

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame")
            break
        results = model(frame[..., ::-1], verbose=False) 
        has_detections = results[0].boxes is not None and len(results[0].boxes) > 0
        current_time = time.time()

        if has_detections:
            if not light_on:
                send_esp32_command("/on")
                light_on = True
                print(" Bacteria detected! LED turned ON.")
            last_detection_time = current_time
        else:
            if light_on and (current_time - last_detection_time > NO_DETECTION_TIMEOUT):
                send_esp32_command("/off")
                light_on = False
                print(" No bacteria detected. LED turned OFF.")
            elif light_on:
                print(" Monitoring... UV stays ON (recent detection).")

        annotated_frame = results[0].plot()  
        cv2.imshow('Webcam Bacteria Detection', annotated_frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    if light_on:
        send_esp32_command("/off")
        print(" Script ended. LED turned OFF.")

if __name__ == '__main__':
    main()