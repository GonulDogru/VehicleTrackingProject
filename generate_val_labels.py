from ultralytics import YOLO
import os

model = YOLO("yolov8n.pt")

images_folder = r"C:\Users\Gonul\Desktop\VehicleTrackingProject\datasets\val\images"
labels_folder = r"C:\Users\Gonul\Desktop\VehicleTrackingProject\datasets\val\labels"
os.makedirs(labels_folder, exist_ok=True)

model.predict(
    source=images_folder,
    save_txt=True,
    project=labels_folder,
    exist_ok=True
)
