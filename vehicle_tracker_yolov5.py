import torch
import cv2
import numpy as np
from sort import Sort

# YOLOv5 custom trained model
model = torch.hub.load(
    'ultralytics/yolov5',
    'custom',
    path='runs/detect/yolov5_train_py/weights/best.pt',
    force_reload=True
)

model.conf = 0.4
model.iou = 0.5

# Video
cap = cv2.VideoCapture("trafik_kisa2.mp4")

# SORT tracker
tracker = Sort(max_age=20, min_hits=3, iou_threshold=0.3)

vehicle_count = 0
counted_ids = set()
line_y = 300

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame, size=640)
    detections = []

    for *xyxy, conf, cls in results.xyxy[0]:
        x1, y1, x2, y2 = map(int, xyxy)
        detections.append([x1, y1, x2, y2, float(conf)])

    if len(detections) > 0:
        tracks = tracker.update(np.array(detections))
    else:
        tracks = []

    for track in tracks:
        x1, y1, x2, y2, track_id = map(int, track)
        y_center = (y1 + y2) // 2

        if line_y - 5 < y_center < line_y + 5:
            if track_id not in counted_ids:
                counted_ids.add(track_id)
                vehicle_count += 1

        cv2.rectangle(frame, (x1, y1), (x2, y2), (0,255,0), 2)
        cv2.putText(frame, f"ID {track_id}", (x1, y1-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)

    cv2.line(frame, (0, line_y), (frame.shape[1], line_y), (255,0,0), 2)
    cv2.putText(frame, f"YOLOv5 Vehicle Count: {vehicle_count}",
                (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,255), 3)

    cv2.imshow("YOLOv5 Vehicle Counting", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

print("Toplam Araç Sayısı (YOLOv5):", vehicle_count)
