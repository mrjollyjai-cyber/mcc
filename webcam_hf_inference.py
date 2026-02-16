
import os
import time
import json
import requests
import cv2

';z'
MODEL_ID = os.environ.get("HF_MODEL_ID", "microsoft/Florence-2-base")  # HF model id (default)
FALLBACK_MODEL = os.environ.get("HF_FALLBACK_MODEL", "Salesforce/blip-image-captioning-base")
API_URL = f"https://api-inference.huggingface.co/models/{MODEL_ID}"

HF_TOKEN = os.environ.get("HF_API_TOKEN")
if not HF_TOKEN:
    print("ERROR: HF_API_TOKEN environment variable not set. Do NOT paste tokens into the script or terminal.\n" \
          "Create a token at https://huggingface.co/settings/tokens with only the 'read/inference' scope and set it in your environment:\n" \
          "$env:HF_API_TOKEN = 'hf_...')")
    raise SystemExit(1)

HEADERS = {"Authorization": f"Bearer {HF_TOKEN}"}
try:
    whoami_url = "https://huggingface.co/api/whoami-v2"
    who = requests.get(whoami_url, headers=HEADERS, timeout=10)
    if who.status_code != 200:
        print(f"Unable to verify token scopes (whoami returned {who.status_code}). Aborting for safety.")
        raise SystemExit(1)

    whoj = who.json()
    scopes = whoj.get("scopes") or whoj.get("token", {}).get("scopes") or []
    if not scopes:
        override = os.environ.get("HF_ALLOW_UNVERIFIED_TOKEN", "0").lower() in ("1", "true", "yes")
        if not override:
            print("Could not determine token scopes from whoami response. Aborting to avoid using an over-privileged token.")
            print("If you understand the risk and still want to proceed, set the environment variable HF_ALLOW_UNVERIFIED_TOKEN=1 and re-run the script.\n")
            raise SystemExit(1)
        else:
            print("WARNING: HF_ALLOW_UNVERIFIED_TOKEN is set. Proceeding even though whoami did not return token scopes.")
            print("Make sure you created a minimally-scoped token (read/inference) and revoke it after the demo.")

    print('Token scopes:', scopes)

    excessive = [s for s in scopes if ("write" in s.lower() or "all" in s.lower() or "admin" in s.lower() or "delete" in s.lower() or "upload" in s.lower())]
    if excessive:
        print("Detected excessive token scopes:", excessive)
        print("For safety, the script requires a token with only read/inference scopes (no write/admin/all). Please create a new token with minimal scopes and try again.")
        raise SystemExit(1)

    ok_indicators = [s for s in scopes if any(k in s.lower() for k in ("read", "inference", "models:read", "api:read", "repo:read"))]
    if not ok_indicators:
        override = os.environ.get("HF_ALLOW_UNVERIFIED_TOKEN", "0").lower() in ("1", "true", "yes")
        if not override:
            print("Token does not appear to include any read/inference scopes. Aborting.")
            raise SystemExit(1)
        else:
            print("WARNING: HF_ALLOW_UNVERIFIED_TOKEN is set but token did not report read/inference scopes. Proceeding with caution.")

    pre = requests.post(API_URL, headers=HEADERS, json={"inputs": "ping"}, timeout=10)
    if pre.status_code == 401 or pre.status_code == 403:
        print(f"Authentication failed (status {pre.status_code}). Check that HF_API_TOKEN has 'read/inference' scope and is not revoked.")
        raise SystemExit(1)
    if pre.status_code == 404:
        print(f"Model {MODEL_ID} not found or not hosted for inference (404).\nAttempting to fall back to hosted demo model: {FALLBACK_MODEL}")
        # Switch to fallback
        MODEL_ID = FALLBACK_MODEL
        API_URL = f"https://api-inference.huggingface.co/models/{MODEL_ID}"
        pre2 = requests.post(API_URL, headers=HEADERS, json={"inputs": "ping"}, timeout=10)
        if pre2.status_code != 200:
            print(f"Fallback model {FALLBACK_MODEL} also failed with status {pre2.status_code}. Response: {pre2.text[:200]}")
            raise SystemExit(1)
        print(f"Using fallback model: {FALLBACK_MODEL}")
    elif pre.status_code >= 400:
        print(f"Model preflight returned status {pre.status_code}. Response: {pre.text[:200]}")
        raise SystemExit(1)
except requests.exceptions.RequestException as e:
    print("Preflight request failed (network/timeout):", e)
    print("Ensure you have network access and that the model ID is correct.")
    raise
PROMPT = "<OD>"
CAM_INDEX = 0
SEND_EVERY_N = 4  # send every N frames
MAX_SIDE = 640    # resize longer side to this for speed
TIMEOUT = 30      # seconds for HTTP requests

cap = cv2.VideoCapture(CAM_INDEX)
if not cap.isOpened():
    print(f"Can't open camera index {CAM_INDEX}. Try changing CAM_INDEX in the script.")
    raise SystemExit(1)

frame_count = 0
prev_time = time.time()
last_req_time = 0

print('Starting webcam -> Hugging Face Inference API (press q to quit)')
while True:
    ret, frame = cap.read()
    if not ret:
        print('Failed to grab frame')
        break

    frame_count += 1
    display = frame.copy()

    # Resize while keeping aspect ratio to MAX_SIDE for speed
    h, w = frame.shape[:2]
    scale = min(1.0, MAX_SIDE / max(h, w))
    if scale < 1.0:
        small = cv2.resize(frame, (int(w*scale), int(h*scale)))
    else:
        small = frame

    # Only send every N frames
    if frame_count % SEND_EVERY_N == 0:
        # Encode to JPEG bytes
        _, jpg = cv2.imencode('.jpg', small, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        img_bytes = jpg.tobytes()

        # Prepare multipart: include prompt in JSON form-data field and image in files
        data = {"inputs": json.dumps({"text": PROMPT})}
        files = {"image": ("frame.jpg", img_bytes, "image/jpeg")}

        try:
            last_req_time = time.time()
            resp = requests.post(API_URL, headers=HEADERS, data=data, files=files, timeout=TIMEOUT)
            resp.raise_for_status()
            result = resp.json()
        except requests.exceptions.HTTPError as e:
            print('HTTP error:', e, 'status:', getattr(e.response, 'status_code', None), 'body:', getattr(e.response, 'text', None))
            result = None
        except Exception as e:
            print('Request failed:', e)
            result = None

        # Parse common HF response shapes
        parsed = None
        if isinstance(result, dict):
            # Some models return dict directly
            parsed = result
        elif isinstance(result, list) and len(result) > 0:
            # Or they return a list with a dict first
            parsed = result[0]

        # If we have Florence-like OD output, it may include '<OD>' key
        od = None
        if parsed and "<OD>" in parsed:
            od = parsed["<OD>"]
        elif parsed and any(k.lower().startswith('od') or 'bboxes' in parsed for k in parsed):
            # fallback: find keys with bboxes
            for k, v in parsed.items():
                if isinstance(v, dict) and 'bboxes' in v:
                    od = v
                    break

        # Draw boxes if present
        if od and isinstance(od, dict) and 'bboxes' in od and 'labels' in od:
            # bboxes expected as list of [x1,y1,x2,y2] normalized (0..1). Adjust to small image size
            bboxes = od['bboxes']
            labels = od['labels']
            ih, iw = small.shape[:2]
            for box, label in zip(bboxes, labels):
                try:
                    x1 = int(box[0] * iw)
                    y1 = int(box[1] * ih)
                    x2 = int(box[2] * iw)
                    y2 = int(box[3] * ih)
                except Exception:
                    # If coords already absolute
                    x1, y1, x2, y2 = map(int, box)

                # Scale up to original display size
                sx = display.shape[1] / float(iw)
                sy = display.shape[0] / float(ih)
                rx1, ry1 = int(x1 * sx), int(y1 * sy)
                rx2, ry2 = int(x2 * sx), int(y2 * sy)
                cv2.rectangle(display, (rx1, ry1), (rx2, ry2), (0, 0, 255), 2)
                cv2.putText(display, str(label), (rx1, ry1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,255), 2)

        # Print debug
        if parsed is not None:
            print('API response keys:', list(parsed.keys())[:10])

    # Show FPS and last request latency
    now = time.time()
    fps = 1.0 / (now - prev_time) if frame_count > 1 else 0.0
    last_latency = (time.time() - last_req_time) if last_req_time else 0.0
    prev_time = now
    cv2.putText(display, f"FPS:{fps:.1f} Latency:{last_latency:.2f}s", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)

    cv2.imshow('HF Florence-2 Inference', display)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print('Finished')
