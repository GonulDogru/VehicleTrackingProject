from ultralytics import YOLO
import cv2
import numpy as np
from sort import Sort

# === MODEL ===
model = YOLO("yolov8n.pt")



# === VIDEO ===
input_video = "trafik_kisa2.mp4"
output_video = "static/output_yolov8_counted.mp4"

cap = cv2.VideoCapture(input_video)
w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS)

writer = cv2.VideoWriter(
    output_video,
    cv2.VideoWriter_fourcc(*"mp4v"),
    fps,
    (w, h)
)

# === TRACKER ===
tracker = Sort(max_age=20, min_hits=3, iou_threshold=0.3)

line_y = int(h * 0.65)
vehicle_count = 0
counted_ids = set()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    detections = []
    results = model(frame, device="cpu", verbose=False)

    for r in results:
        for box in r.boxes:
            cls = int(box.cls[0])
            name = model.names[cls]

            if name in ["car", "bus", "truck", "motorbike"]:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                conf = float(box.conf[0])
                detections.append([x1, y1, x2, y2, conf])

    tracks = tracker.update(np.array(detections)) if detections else []

    for t in tracks:
        x1, y1, x2, y2, tid = map(int, t)
        cy = (y1 + y2) // 2

        if line_y - 6 < cy < line_y + 6 and tid not in counted_ids:
            counted_ids.add(tid)
            vehicle_count += 1

        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame, f"ID {tid}", (x1, y1 - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    cv2.line(frame, (0, line_y), (w, line_y), (255, 0, 0), 2)
    cv2.putText(frame, f"Vehicle Count: {vehicle_count}",
                (30, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1,
                (0, 255, 255), 3)

    writer.write(frame)

cap.release()
writer.release()

print("Bitti.")
print("Kaydedilen video:", output_video)
print("Toplam araç:", vehicle_count)
