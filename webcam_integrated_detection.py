import cv2
import numpy as np
import requests
import time
import random
import threading
import json
import os
import psutil  
from ultralytics import YOLO
from flask import Flask, Response

app = Flask(__name__)
cap = cv2.VideoCapture(0) 

BACKEND_URL = 'http://localhost:5000'
DETECTION_ENDPOINT = f'{BACKEND_URL}/api/robot/detections'
STATUS_BASE = f'{BACKEND_URL}/api/robot'

ESP32_IP = "192.168.212.183"  
ESP32_PORT = 80
ESP32_BASE_URL = f"http://{ESP32_IP}:{ESP32_PORT}"


light_on = False
last_detection_time = 0
NO_DETECTION_TIMEOUT = 4 

def send_led_command(endpoint):
    """Send HTTP GET to ESP32 /on or /off"""
    try:
        response = requests.get(f"{ESP32_BASE_URL}{endpoint}", timeout=5)
        if response.status_code == 200:
            print(f" UV LED Command Sent: {response.text}")
        else:
            print(f" UV LED Command Failed: HTTP {response.status_code}")
    except requests.exceptions.RequestException as e:
        print(f" Failed to reach ESP32 for UV LED: {e}")


stage1_path = r'D:\jeeva\project sterilysense\bacteria_two_stage\runs\train_stage1\weights\best.pt'
if os.path.exists(stage1_path):
    model_stage1 = YOLO(stage1_path)
    print("✅ Loaded Stage1 model (surface detection).")
else:
    print("Stage1 model not found, downloading/using yolov8n.pt.")
    model_stage1 = YOLO('yolov8n.pt')  # Auto-downloads if missing

stage2_path = r'D:\jeeva\project sterilysense\bacteria_two_stage\runs\train_stage2\stage2_micro\weights\best.pt'
if os.path.exists(stage2_path):
    model_stage2 = YOLO(stage2_path)
    print("✅ Loaded Stage2 model (micro detection).")
else:
    print("Stage2 model not found, using yolov8n.pt fallback.")
    model_stage2 = YOLO('yolov8n.pt')

# Get real laptop status as robot data (battery from psutil; status based on it)
def get_robot_data():
    battery = psutil.sensors_battery()
    battery_percent = battery.percent if battery else random.randint(30, 95)  # Fallback if no battery (desktop)
    is_charging = battery.power_plugged if battery else False
    status = 'ACTIVE' if battery_percent > 20 else 'INACTIVE'  # Laptop low battery → robot "inactive"
    location = f'Room-{random.randint(1, 3)}, Sector: {random.choice(["A", "B", "C"])}'  # Simulate; add GPS later
    
    data = {
        'status': status,
        'battery': int(battery_percent),
        'location': location,
        'connectivity': 'Online' if status == 'ACTIVE' else 'Offline',  # Matches your Robot type
        'uptime': f"{int(time.time() % 86400 / 3600)}h {random.randint(0, 59)}m",  # Simulate uptime
        'lastUpdate': int(time.time() * 1000)  # Timestamp ms
    }
    print(f"🔋 Laptop battery: {battery_percent}% (charging: {is_charging}) → Robot status: {data}")
    return data

# Send robot status to backend (partial updates + full)
def send_status():
    data = get_robot_data()
    try:
        # Partial updates (your original endpoints)
        requests.post(f'{STATUS_BASE}/status', json={'status': data['status']}, timeout=5)
        requests.post(f'{STATUS_BASE}/battery', json={'battery': data['battery']}, timeout=5)
        requests.post(f'{STATUS_BASE}/location', json={'location': data['location']}, timeout=5)
        requests.post(f'{STATUS_BASE}/connectivity', json={'connectivity': data['connectivity']}, timeout=5)
        requests.post(f'{STATUS_BASE}/uptime', json={'uptime': data['uptime']}, timeout=5)
        
        # Full status for initial load (matches fetchRobotData)
        requests.post(f'{STATUS_BASE}/all', json={'robots': [data]}, timeout=5)
        
        print(f"✅ Sent robot status: {data}")
    except Exception as e:
        print(f"❌ Error sending status: {e}")

# Send detections to backend (BacteriaDetection format)
def send_detections(results_stage1, results_stage2, timestamp):
    detections_stage1 = []
    for r in results_stage1:
        if r.boxes is not None:
            for box in r.boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                conf = box.conf[0].cpu().numpy()
                cls = int(box.cls[0].cpu().numpy())
                label = r.names[cls]  # e.g., 'bacteria_surface'
                contamination = 'high' if conf > 0.7 else 'low'
                detections_stage1.append({
                    'x': int(x1), 'y': int(y1), 'width': int(x2 - x1), 'height': int(y2 - y1),
                    'label': f"{label}_{contamination}", 'confidence': float(conf)
                })

    detections_stage2 = []
    for r in results_stage2:
        if r.boxes is not None:
            for box in r.boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                conf = box.conf[0].cpu().numpy()
                cls = int(box.cls[0].cpu().numpy())
                label = r.names[cls]  # e.g., 'bacteria_micro'
                contamination = 'high' if conf > 0.7 else 'low'
                detections_stage2.append({
                    'x': int(x1), 'y': int(y1), 'width': int(x2 - x1), 'height': int(y2 - y1),
                    'label': f"{label}_{contamination}", 'confidence': float(conf)
                })

    all_detections = detections_stage1 + detections_stage2
    data = {
        'timestamp': int(timestamp * 1000),  # ms for types
        'areas': all_detections,
        'contaminationLevels': {
            'high': len([d for d in all_detections if 'high' in d['label']]),
            'low': len([d for d in all_detections if 'low' in d['label']])
        }
    }

    if all_detections:  # Only send if detections found
        try:
            response = requests.post(DETECTION_ENDPOINT, json=data, timeout=5)
            if response.status_code == 200:
                print(f"✅ Sent {len(all_detections)} detections (High: {data['contaminationLevels']['high']})")
            else:
                print(f"⚠️ Detection send failed: {response.status_code} - {response.text}")
        except Exception as e:
            print(f"❌ Error sending detections: {e}")

    global light_on, last_detection_time
    current_time = time.time()
    
    if all_detections: 
        if not light_on:
            send_led_command("/on")
            light_on = True
            print("🛡️ Bacteria detected! UV LED turned ON.")
        last_detection_time = current_time
    else: 
        if light_on and (current_time - last_detection_time > NO_DETECTION_TIMEOUT):
            send_led_command("/off")
            light_on = False
            print("✅ No bacteria for 4s. UV LED turned OFF.")
        elif light_on:
            print("⏳ Monitoring... UV LED stays ON (recent detection).")

def gen_frames():
    frame_count = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            print("❌ Failed to read frame from webcam.")
            break
        
        timestamp = time.time()

        # YOLO inference (BGR to RGB)
        results_stage1 = model_stage1(frame[..., ::-1], verbose=False)
        results_stage2 = model_stage2(frame[..., ::-1], verbose=False)

        # Send detections (throttle: every 3 frames ~10 FPS)
        if frame_count % 3 == 0:
            send_detections(results_stage1, results_stage2, timestamp)

        # Annotate frame for stream (use Stage2 for preview)
        annotated_frame = results_stage2[0].plot() if len(results_stage2) > 0 else frame

        ret, buffer = cv2.imencode('.jpg', annotated_frame)
        frame_bytes = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

        frame_count += 1
        time.sleep(0.033)  # ~30 FPS for smooth stream

@app.route('/live')
def video_feed():
    return Response(gen_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

# Optional: Debug window (uncomment to show local preview)
# cv2.namedWindow('Debug Preview', cv2.WINDOW_NORMAL)
# In gen_frames: cv2.imshow('Debug Preview', annotated_frame); if cv2.waitKey(1) & 0xFF == ord('q'): break

if __name__ == '__main__':
    if not cap.isOpened():
        print(" Cannot open webcam. Check permissions/index.")
        exit()
    
    print(" Webcam opened. Starting detection + stream...")
    
    # Initial status send
    send_status()
    
    # Background thread: Send status every 10s
    def status_loop():
        while True:
            send_status()
            time.sleep(10)
    threading.Thread(target=status_loop, daemon=True).start()

    print(f"📹 Stream: http://localhost:8000/live")
    print("🚀 Backend sends: Detections to /api/robot/detections, Status to /api/robot/*")
    print(f"🛡️ ESP32 UV LED Control: http://{ESP32_IP}:{ESP32_PORT}/on or /off (auto-triggered by bacteria; off after 4s)")
    app.run(host='0.0.0.0', port=8000, debug=True, threaded=True)
    
    # Cleanup
    cap.release()
