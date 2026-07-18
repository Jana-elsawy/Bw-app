import os
import uuid
import cv2
from collections import deque
from fastapi import FastAPI, UploadFile, File
from fastapi.responses import FileResponse, JSONResponse
from ultralytics import YOLO

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "new_data_best.pt")
UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

app = FastAPI()

if not os.path.isfile(MODEL_PATH):
    print(f"WARNING: model not found at {MODEL_PATH}")
model = YOLO(MODEL_PATH)

BALL, CAR, FALLEN, STANDING = 0, 1, 2, 3
CONF_THRESHOLDS = {BALL: 0.2, CAR: 0.3, FALLEN: 0.3, STANDING: 0.5}
COLORS = {BALL: (0, 140, 255), CAR: (255, 255, 0), FALLEN: (0, 0, 255), STANDING: (0, 200, 0)}
IMPACT_MARGIN = 20
PIN_MATCH_DIST = 120
FALLEN_CONFIRM = 3


def boxes_close(a, b, margin=0):
    return not (a[2] < b[0] - margin or a[0] > b[2] + margin or a[3] < b[1] - margin or a[1] > b[3] + margin)


def get_center(box):
    return ((box[0] + box[2]) // 2, (box[1] + box[3]) // 2)


def center_dist(c1, c2):
    return ((c1[0] - c2[0]) ** 2 + (c1[1] - c2[1]) ** 2) ** 0.5


def process_video(input_path: str, output_path: str):
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise RuntimeError("Could not open input video")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30

    out = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not out.isOpened():
        raise RuntimeError("Could not create output video")

    impact_started = False
    car_path = deque(maxlen=500)
    pin_tracker = {}
    next_pin_id = 0
    fall_order_counter = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        annotated = frame.copy()
        standing_count = fallen_count = 0
        ball_boxes, car_boxes, pin_boxes, pin_detections = [], [], [], []

        results = model(frame, conf=0.2, iou=0.5, verbose=False)[0]
        if results.boxes is not None:
            for box, cls_id, conf in zip(results.boxes.xyxy, results.boxes.cls, results.boxes.conf):
                cls_id, conf = int(cls_id), float(conf)
                if conf < CONF_THRESHOLDS.get(cls_id, 999):
                    continue
                x1, y1, x2, y2 = map(int, box.tolist())

                if cls_id == BALL:
                    label = f"Ball {conf:.2f}"; ball_boxes.append((x1, y1, x2, y2))
                elif cls_id == CAR:
                    label = f"Car {conf:.2f}"; car_boxes.append((x1, y1, x2, y2)); car_path.append(get_center((x1, y1, x2, y2)))
                elif cls_id == FALLEN:
                    fallen_count += 1; label = f"Fallen {conf:.2f}"; pin_boxes.append((x1, y1, x2, y2)); pin_detections.append((x1, y1, x2, y2, FALLEN))
                elif cls_id == STANDING:
                    standing_count += 1; label = f"Standing {conf:.2f}"; pin_boxes.append((x1, y1, x2, y2)); pin_detections.append((x1, y1, x2, y2, STANDING))
                else:
                    continue

                color = COLORS[cls_id]
                cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
                cv2.putText(annotated, label, (x1, max(y1 - 8, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2, cv2.LINE_AA)

        if not impact_started and (car_boxes + ball_boxes) and pin_boxes:
            impact_started = any(boxes_close(t, p, IMPACT_MARGIN) for t in (car_boxes + ball_boxes) for p in pin_boxes)

        matched_ids = set()
        for px1, py1, px2, py2, p_cls in pin_detections:
            center = get_center((px1, py1, px2, py2))
            best_id, best_dist = None, PIN_MATCH_DIST
            for pid, pdata in pin_tracker.items():
                if pid in matched_ids:
                    continue
                d = center_dist(center, pdata["center"])
                if d < best_dist:
                    best_dist, best_id = d, pid

            if best_id is not None:
                matched_ids.add(best_id)
                t = pin_tracker[best_id]
                t.update({"center": center, "last_box": (px1, py1, px2, py2), "state": p_cls})
                if p_cls == STANDING:
                    t["ever_standing"] = True; t["consec_fallen"] = 0
                else:
                    t["consec_fallen"] = t.get("consec_fallen", 0) + 1
                    if impact_started and t["ever_standing"] and t["fall_order"] is None and t["consec_fallen"] >= FALLEN_CONFIRM:
                        fall_order_counter += 1; t["fall_order"] = fall_order_counter
            else:
                pin_tracker[next_pin_id] = {"center": center, "last_box": (px1, py1, px2, py2), "state": p_cls, "fall_order": None, "ever_standing": p_cls == STANDING, "consec_fallen": 1 if p_cls == FALLEN else 0}
                next_pin_id += 1

        pts = list(car_path)
        for i in range(1, len(pts)):
            cv2.line(annotated, pts[i - 1], pts[i], (255, 255, 0), max(1, int((i / len(pts)) * 4)))

        for t in pin_tracker.values():
            if t["fall_order"] is not None:
                bx1, by1, _, _ = t["last_box"]
                cv2.putText(annotated, f"#{t['fall_order']}", (bx1, max(by1 - 28, 20)), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 255), 2, cv2.LINE_AA)

        cv2.putText(annotated, f"Standing: {standing_count}", (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 0), 2)
        cv2.putText(annotated, f"Fallen: {fallen_count}", (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        cv2.putText(annotated, f"Score: {fall_order_counter}/10", (20, 105), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        out.write(annotated)

    cap.release()
    out.release()


@app.get("/")
def health():
    return {"status": "server is running"}


@app.post("/process-video")
async def process_video_endpoint(file: UploadFile = File(...)):
    job_id = str(uuid.uuid4())
    input_path = os.path.join(UPLOAD_DIR, f"{job_id}_{file.filename}")
    output_path = os.path.join(OUTPUT_DIR, f"{job_id}_processed.mp4")

    with open(input_path, "wb") as f:
        f.write(await file.read())

    try:
        process_video(input_path, output_path)
        return FileResponse(output_path, media_type="video/mp4", filename="processed.mp4")
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})
