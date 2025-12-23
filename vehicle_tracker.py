from ultralytics import YOLO
import cv2
import numpy as np
from sort import Sort

# YOLOv8 modelini yükle
model = YOLO("yolov8n.pt")


cap = cv2.VideoCapture("trafik_kisa2.mp4")

tracker = Sort(max_age=20, min_hits=3, iou_threshold=0.3)

vehicle_count = 0
counted_ids = set()

line_y = 300

while True:
    ret, frame = cap.read()
    if not ret:
        break

    detections = []

    # YOLO tespiti
    results = model(frame, device="cpu", verbose=False)

    for result in results:
        for box in result.boxes:
            cls = int(box.cls[0])
            class_name = model.names[cls]

            if class_name in ["car", "bus", "truck", "motorbike"]:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                conf = float(box.conf[0])

                detections.append([x1, y1, x2, y2, conf])

    # SORT update
    if len(detections) > 0:
        tracks = tracker.update(np.array(detections))
    else:
        tracks = []

    # Track edilen araçlar
    for track in tracks:
        x1, y1, x2, y2, track_id = map(int, track)

        x_center = (x1 + x2) // 2
        y_center = (y1 + y2) // 2

        # Kutu ve ID çiz
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame, f"ID {track_id}", (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.circle(frame, (x_center, y_center), 4, (0, 0, 255), -1)

        # Çizgiyi geçtiyse say
        if line_y - 5 < y_center < line_y + 5:
            if track_id not in counted_ids:
                vehicle_count += 1
                counted_ids.add(track_id)

    # Sayım çizgisi
    cv2.line(frame, (0, line_y), (frame.shape[1], line_y), (255, 0, 0), 2)

    # Sayaç
    cv2.putText(frame, f"Vehicle Count: {vehicle_count}", (30, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 3)

    cv2.imshow("Vehicle Counting", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
