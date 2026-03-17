import cv2
import numpy as np
import matplotlib.pyplot as plt
import os
from ultralytics import YOLO

plt.rcParams['font.family'] = 'DejaVu Sans'

# ===================== 【唯一正确路径】 =====================
UPLOAD_FOLDER = "/Users/karcenzheng/Downloads/毕业论文/郑嘉诚毕业论文新2/干实验部分/InVitro_Assay_Analysis/microscope_observation"
OUTPUT_FOLDER = "/Users/karcenzheng/Downloads/毕业论文/郑嘉诚毕业论文新2/干实验部分/InVitro_Assay_Analysis/"
MODEL_PATH = "/Users/karcenzheng/Downloads/毕业论文/郑嘉诚毕业论文新2/干实验部分/InVitro_Assay_Analysis/runs/detect/zebrafish_detector2/weights/best.pt"
REFERENCE_IMAGE = None  # 暂时关闭，避免报错

# 要分析的图片
IMAGE_LIST = [
    ("S1.jpg", "Sample 1"),
    ("S2.jpg", "Sample 2"),
    ("S3.jpg", "Sample 3"),
    ("overdose.jpg", "Sample 4"),
]

# 加载训练好的YOLO模型
model = YOLO(MODEL_PATH)

# ==============================================================================
# 特征提取
# ==============================================================================
def extract_features(img):
    h, w = img.shape[:2]
    scale = min(1.0, 800 / max(h, w))
    img = cv2.resize(img, (int(w * scale), int(h * scale)))

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    H, S, V = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

    orange_mask = (H >= 5) & (H <= 28) & (S > 80) & (V > 120)
    orange_ratio = np.mean(orange_mask)

    # 前景
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7,7))
    closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, k, iterations=2)
    fg_ratio = np.mean(closed>0)
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    valid_contours = [c for c in contours if cv2.contourArea(c)>300]

    max_solidity = 0.0
    if valid_contours:
        solidity_list = [cv2.contourArea(c)/cv2.contourArea(cv2.convexHull(c)) for c in valid_contours]
        max_solidity = max(solidity_list)

    # ===================== YOLO 肝脏检测 =====================

    #
    liver_boxes = []
    filtered_boxes = []
    for (x1, y1, x2, y2) in liver_boxes:
        cx = (x1 + x2) // 2
        cy = (y1 + y2) // 2
        # 检查中心点是否在任意鱼体轮廓内
        in_fish = False
        for cnt in valid_contours:
            if cv2.pointPolygonTest(cnt, (cx, cy), False) >= 0:
                in_fish = True
                break
        if in_fish:
            filtered_boxes.append((x1, y1, x2, y2))
    liver_boxes = filtered_boxes
    # 原来的代码：
    results = model.predict(img, conf=0.25)
    for box in results[0].boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        liver_boxes.append((x1, y1, x2, y2))

    # 改成：过滤置信度 + 过滤大小 + 非极大值抑制(NMS)
    results = model.predict(img, conf=0.05, iou=0.20)  # 提高置信度阈值，减少重叠
    liver_boxes = []
    for box in results[0].boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        w = x2 - x1
        h = y2 - y1
        # 过滤太小/太大的框（肝脏应该是中等大小）
        if w < 20 or h < 20 or w > 200 or h > 200:
            continue
        liver_boxes.append((x1, y1, x2, y2))

    pale_liver_values = []
    pale_mask = np.zeros_like(S, bool)

    for (x1,y1,x2,y2) in liver_boxes:
        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(img.shape[1], x2)
        y2 = min(img.shape[0], y2)
        roi = img[y1:y2, x1:x2]
        if roi.size < 20:
            continue
        roi_hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        rS, rV = roi_hsv[...,1], roi_hsv[...,2]
        pale = np.mean((rS < 50) & (rV > 160))
        pale_liver_values.append(pale)
        pale_mask[y1:y2, x1:x2] = (rS < 50) & (rV > 160)

    mean_liver_pale = float(np.mean(pale_liver_values)) if pale_liver_values else 0.0
    pale_ratio = np.mean(pale_mask)

    return {
        "img": img,
        "orange_ratio": orange_ratio,
        "pale_ratio": pale_ratio,
        "fg_ratio": fg_ratio,
        "max_solidity": max_solidity,
        "mean_liver_pale": mean_liver_pale,
        "contours": valid_contours,
        "liver_boxes": liver_boxes,
        "fg_mask": closed,
        "pale_mask": (pale_mask * 255).astype(np.uint8),
    }

# ==============================================================================
# 分类打分
# ==============================================================================
def classify(feat):
    if feat["orange_ratio"] > 0.40:
        return 3, "Astaxanthin Overdose", "#8e44ad"

    score = 0
    if feat["pale_ratio"] > 0.025: score +=2
    elif feat["pale_ratio"]>0.010: score +=1
    if feat["max_solidity"]>0.65: score +=1
    if feat["fg_ratio"]>0.28: score +=1
    if feat["mean_liver_pale"]>0.12: score +=1

    score = min(score,3)
    color_map = {0:"#27ae60",1:"#f39c12",2:"#e67e22",3:"#e74c3c"}
    label_map = {0:"None",1:"Healthy",2:"Liver Damage",3:"Severe Damage"}
    return score, label_map[score], color_map[score]

# ==============================================================================
# 运行分析
# ==============================================================================
results = []
for fname, title in IMAGE_LIST:
    path = os.path.join(UPLOAD_FOLDER, fname)
    img = cv2.imread(path)
    if img is None:
        print(f"[WARN] 找不到图片: {path}")
        continue
    feat = extract_features(img)
    score, label, color = classify(feat)
    results.append((title, feat, score, label, color))

if len(results) == 0:
    print("❌ 没有成功加载任何图片！")
    exit()

# ==============================================================================
# 绘图
# ==============================================================================
n_samples = len(results)
fig, axes = plt.subplots(n_samples, 3, figsize=(14, 10))
fig.patch.set_facecolor("white")

for row, (title, feat, score, label, color) in enumerate(results):
    img_rgb = cv2.cvtColor(feat["img"], cv2.COLOR_BGR2RGB)
    display = img_rgb.copy()
    cv2.drawContours(display, feat["contours"], -1, (0,255,0), 2)

    for (x1,y1,x2,y2) in feat["liver_boxes"]:
        cv2.rectangle(display, (x1,y1), (x2,y2), (255,0,0), 2)

    axes[row,0].imshow(display)
    axes[row,0].set_title(f"{title}: {label} ({score}/3)", color=color, fontweight='bold')
    axes[row,1].imshow(feat["fg_mask"], cmap='gray')
    axes[row,2].imshow(feat["pale_mask"], cmap='jet')

    for ax in axes[row]:
        ax.axis("off")

plt.tight_layout()
out_path = os.path.join(OUTPUT_FOLDER, "zebrafish_yolo_result.pdf")
plt.savefig(out_path, dpi=600, bbox_inches='tight')

# ==============================================================================
# 柱状图
# ==============================================================================
fig2, ax = plt.subplots(figsize=(8,4))
names = [r[0] for r in results]
scores = [r[2] for r in results]
colors = [r[4] for r in results]

ax.bar(names, scores, color=colors, edgecolor='black', linewidth=1)
ax.set_ylim(0, 3.5)
ax.set_yticks([0,1,2,3])
ax.set_yticklabels(["None", "Healthy", "Liver Damage", "Severe Damage"])
ax.set_title("Zebrafish Liver Injury Score", fontweight='bold')
plt.tight_layout()
fig2.savefig(os.path.join(OUTPUT_FOLDER, "zebrafish_score.pdf"), dpi=600)

print(f"✅ 分析完成！图片已保存到:\n{OUTPUT_FOLDER}")
