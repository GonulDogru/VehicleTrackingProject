import pandas as pd
import matplotlib.pyplot as plt

CSV_PATH = "runs/detect/yolov5_train_py/results.csv"

df = pd.read_csv(CSV_PATH)

# Epoch yoksa index kullan
epochs = range(len(df))

plt.figure(figsize=(14, 10))

# ================= 1. TRAIN LOSS =================
plt.subplot(2, 2, 1)
plt.plot(epochs, df["train/box_loss"], label="Box")
plt.plot(epochs, df["train/cls_loss"], label="Cls")
plt.plot(epochs, df["train/dfl_loss"], label="DFL")
plt.title("Train Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid(True)

# ================= 2. VAL LOSS =================
plt.subplot(2, 2, 2)
plt.plot(epochs, df["val/box_loss"], label="Box")
plt.plot(epochs, df["val/cls_loss"], label="Cls")
plt.plot(epochs, df["val/dfl_loss"], label="DFL")
plt.title("Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid(True)

# ================= 3. PRECISION & RECALL (SCATTER) =================
plt.subplot(2, 2, 3)
plt.scatter(df.index, df["metrics/precision(B)"], label="Precision")
plt.scatter(df.index, df["metrics/recall(B)"], label="Recall")
plt.title("Precision & Recall (Epoch-wise)")
plt.xlabel("Epoch")
plt.ylabel("Score")
plt.legend()
plt.grid(True)

# ================= 4. MAP (SCATTER) =================
plt.subplot(2, 2, 4)
plt.scatter(df.index, df["metrics/mAP50(B)"], label="mAP@0.5")
plt.scatter(df.index, df["metrics/mAP50-95(B)"], label="mAP@0.5:0.95")
plt.title("mAP Metrics (Epoch-wise)")
plt.xlabel("Epoch")
plt.ylabel("Score")
plt.legend()
plt.grid(True)

plt.suptitle("YOLOv5 Training Metrics Summary", fontsize=16)
plt.tight_layout()
plt.show()
