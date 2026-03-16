import cv2
import numpy as np
import matplotlib.pyplot as plt
import os

plt.rcParams['font.family'] = 'DejaVu Sans'

# --------------------------
# PATH CONFIGURATION
# --------------------------
UPLOAD_FOLDER = "InVitro_Assay_Analysis/microscope_observation"
OUTPUT_FOLDER = "InVitro_Assay_Analysis/体外试验记录分析/"
REFERENCE_IMAGE = "InVitro_Assay_Analysis/Danio rerio.png"

IMAGE_LIST = [
    ("903a92e43db860701cd94dba8fdc7748.jpg", "Sample 1"),
    ("12614d2b487a95a85688060c54c5feb2.jpg", "Sample 2"),
    ("b0abf17f31bca8119269b6f86b7c1c42.jpg", "Sample 3"),
    ("f08f67b81c346d5eecf23b4e7d189d51.jpg", "Sample 4"),
]

# ==============================================================================
# Feature Extraction
# ==============================================================================
def extract_features(img):
    h, w = img.shape[:2]
    scale = min(1.0, 800 / max(h, w))
    img = cv2.resize(img, (int(w * scale), int(h * scale)))

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    H, S, V = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

    # Orange background (astaxanthin)
    orange_mask = (H >= 5) & (H <= 28) & (S > 80) & (V > 120)
    orange_ratio = np.mean(orange_mask)

    # Pale area
    pale_mask = (S < 40) & (V > 180)
    pale_ratio = np.mean(pale_mask)

    # Foreground segmentation
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, k, iterations=2)
    fg_ratio = np.mean(closed > 0)

    # Contours
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    valid_contours = [c for c in contours if cv2.contourArea(c) > 300]

    solidity_list = []
    for cnt in valid_contours:
        area = cv2.contourArea(cnt)
        hull = cv2.convexHull(cnt)
        hull_area = cv2.contourArea(hull)
        solidity_list.append(area / (hull_area + 1e-6))

    max_solidity = max(solidity_list) if solidity_list else 0.0

    # Liver ROI (from anatomy reference)
    pale_liver_values = []
    for cnt in valid_contours[:3]:
        xb, yb, wb, hb = cv2.boundingRect(cnt)
        x1 = xb + int(wb * 0.2)
        x2 = xb + int(wb * 0.5)
        roi = img[yb:yb+hb, x1:x2]
        if roi.size < 100:
            continue
        roi_hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        rS, rV = roi_hsv[..., 1], roi_hsv[..., 2]
        pale = np.mean((rS < 45) & (rV > 170))
        pale_liver_values.append(pale)

    mean_liver_pale = float(np.mean(pale_liver_values)) if pale_liver_values else 0.0

    return {
        "img": img,
        "orange_ratio": orange_ratio,
        "pale_ratio": pale_ratio,
        "fg_ratio": fg_ratio,
        "max_solidity": max_solidity,
        "mean_liver_pale": mean_liver_pale,
        "contours": valid_contours,
        "fg_mask": closed,
        "pale_mask": (pale_mask * 255).astype(np.uint8),
    }

# ==============================================================================
# Classification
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
    label_map = {0:"Healthy",1:"Mild Damage",2:"Liver Damage",3:"Severe Damage"}
    return score, label_map[score], color_map[score]

# ==============================================================================
# Run Analysis
# ==============================================================================
results = []
for fname, title in IMAGE_LIST:
    path = os.path.join(UPLOAD_FOLDER, fname)
    img = cv2.imread(path)
    if img is None:
        print(f"[WARN] Cannot load {path}")
        continue
    feat = extract_features(img)
    score, label, color = classify(feat)
    results.append((title, feat, score, label, color))

# ==============================================================================
# CLEAN PLOTTING (NO BUG)
# ==============================================================================
n_samples = len(results)
fig, axes = plt.subplots(n_samples + 1, 3, figsize=(14, 12))
fig.patch.set_facecolor("white")

# Reference row
ref_img = cv2.imread(REFERENCE_IMAGE)
if ref_img is not None:
    ref_rgb = cv2.cvtColor(ref_img, cv2.COLOR_BGR2RGB)
    axes[0,0].imshow(ref_rgb)
axes[0,0].set_title("Zebrafish Reference", fontweight='bold')
axes[0,1].set_title("Liver ROI (Anterior Body)")
axes[0,2].set_title("Pale Area (Liver Damage)")
for ax in axes[0]:
    ax.axis("off")

# Plot each sample
for row, (title, feat, score, label, color) in enumerate(results, 1):
    img_rgb = cv2.cvtColor(feat["img"], cv2.COLOR_BGR2RGB)
    display = img_rgb.copy()

    # Draw contours
    cv2.drawContours(display, feat["contours"], -1, (0,255,0), 2)

    # Draw liver ROI boxes
    for cnt in feat["contours"][:3]:
        xb, yb, wb, hb = cv2.boundingRect(cnt)
        cv2.rectangle(display,
                      (xb + int(wb*0.2), yb),
                      (xb + int(wb*0.5), yb+hb),
                      (255,0,0), 2)

    axes[row,0].imshow(display)
    axes[row,0].set_title(f"{title}: {label} ({score}/3)", color=color, fontweight='bold')

    axes[row,1].imshow(feat["fg_mask"], cmap='gray')
    axes[row,2].imshow(feat["pale_mask"], cmap='jet')

    for ax in axes[row]:
        ax.axis("off")

plt.tight_layout()
fig.savefig(os.path.join(OUTPUT_FOLDER, "zebrafish_clean_analysis.png"), dpi=150, bbox_inches='tight')

# ==============================================================================
# Score Bar Plot
# ==============================================================================
fig2, ax = plt.subplots(figsize=(8,4))
names = [r[0] for r in results]
scores = [r[2] for r in results]
colors = [r[4] for r in results]

ax.bar(names, scores, color=colors, edgecolor='black', linewidth=1)
ax.set_ylim(0, 3.5)
ax.set_yticks([0,1,2,3])
ax.set_yticklabels(["Healthy","Mild","Damage","Severe"])
ax.set_title("Zebrafish Liver Injury Score", fontweight='bold')
plt.tight_layout()
fig2.savefig(os.path.join(OUTPUT_FOLDER, "zebrafish_score_summary.png"), dpi=150)

print("✅ Analysis completed successfully! Images saved.")