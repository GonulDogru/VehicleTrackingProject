from ultralytics import YOLO

def train_yolov5():
    # YOLOv5 small modeli (CPU için uygun)
    model = YOLO("yolov5s.pt")

    model.train(
        data="datasets/traffic_vehicles/data.yaml",
        epochs=20,
        imgsz=640,
        batch=8,
        device="cpu",
        project="runs/detect",
        name="yolov5_train_py",
        verbose=True
    )

if __name__ == "__main__":
    train_yolov5()
