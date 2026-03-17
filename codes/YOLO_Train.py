from ultralytics import YOLO
import pandas as pd
import os

# ======================== 固定配置 ========================
MODEL = "yolov8s.pt"
EPOCHS = 50
BATCH = 4
IMG_SIZE = 640
PATIENCE = 7
DATA_YAML = "zebrafish_data.yaml"

# ===================== 自动生成正确YAML =====================
with open(DATA_YAML, "w") as f:
    f.write("""
path: .
train: labels/train
val: labels/train
nc: 1
names: [zebrafish]
""")

# ======================= 开始训练 =======================
model = YOLO(MODEL)
model.train(
    data=DATA_YAML,
    epochs=EPOCHS,
    batch=BATCH,
    imgsz=IMG_SIZE,
    patience=PATIENCE,
    val=True,
    plots=True,
    name="zebrafish_detector"
)

# ===================== ✅ 正确保存 CSV =====================
# 自动从训练结果目录读取 results.csv
csv_path = "runs/detect/zebrafish_detector/results.csv"
if os.path.exists(csv_path):
    df = pd.read_csv(csv_path)
    df.to_csv("training_results.csv", index=False, encoding="utf-8")
    print("✅ 训练日志已保存 → training_results.csv")
else:
    print("⚠️ 未找到训练日志")

print("🎯 最佳模型 → runs/detect/zebrafish_detector/weights/best.pt")
