import cv2
import os
import glob

# ===================== Configuration =====================
IMAGE_FOLDER = "microscope_observation"  # Folder containing all images
SAVE_LABEL_FOLDER = "labels/train"  # Auto-save annotations here
IMAGE_EXT = ["*.jpg", "*.png", "*.jpeg"]
# =========================================================

os.makedirs(SAVE_LABEL_FOLDER, exist_ok=True)
image_paths = []
for ext in IMAGE_EXT:
    image_paths.extend(glob.glob(os.path.join(IMAGE_FOLDER, ext)))

# 全局变量
drawing = False
ix, iy = -1, -1
current_boxes = []
img = None
img_display = None
img_h, img_w = 0, 0

def mouse_event(event, x, y, flags, param):
    global drawing, ix, iy, img_display, current_boxes
    if event == cv2.EVENT_LBUTTONDOWN:
        drawing = True
        ix, iy = x, y
    elif event == cv2.EVENT_MOUSEMOVE:
        if drawing:
            tmp = img_display.copy()
            cv2.rectangle(tmp, (ix, iy), (x, y), (0, 0, 255), 2)
            cv2.imshow("Annotate Liver | SPACE=Next | R=Reset | Q=Quit", tmp)
    elif event == cv2.EVENT_LBUTTONUP:
        drawing = False
        cv2.rectangle(img_display, (ix, iy), (x, y), (0, 0, 255), 2)
        current_boxes.append((ix, iy, x, y))
        cv2.imshow("Annotate Liver | SPACE=Next | R=Reset | Q=Quit", img_display)

def annotate_one(img_path):
    global img, img_display, current_boxes, img_h, img_w
    img = cv2.imread(img_path)
    img_h, img_w = img.shape[:2]
    h, w = img.shape[:2]
    scale = 800 / max(h, w)
    img = cv2.resize(img, (int(w*scale), int(h*scale)))
    img_display = img.copy()
    current_boxes = []

    cv2.namedWindow("Annotate Liver | SPACE=Next | R=Reset | Q=Quit")
    cv2.setMouseCallback("Annotate Liver | SPACE=Next | R=Reset | Q=Quit", mouse_event)

    while True:
        cv2.imshow("Annotate Liver | SPACE=Next | R=Reset | Q=Quit", img_display)
        key = cv2.waitKey(1) & 0xFF
        if key == ord(' '): break
        if key == ord('r'):
            current_boxes = []
            img_display = img.copy()
        if key == ord('q'):
            cv2.destroyAllWindows()
            exit()
    cv2.destroyAllWindows()
    return current_boxes

def save_yolo_label(img_name, boxes, img_w, img_h):
    label_path = os.path.join(SAVE_LABEL_FOLDER, os.path.splitext(img_name)[0] + ".txt")
    lines = []
    for (x1, y1, x2, y2) in boxes:
        x1, y1, x2, y2 = map(float, [x1, y1, x2, y2])
        cx = (x1 + x2) / 2.0 / img_w
        cy = (y1 + y2) / 2.0 / img_h
        bw = abs(x2 - x1) / img_w
        bh = abs(y2 - y1) / img_h
        lines.append(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
    with open(label_path, "w") as f:
        f.write("\n".join(lines))

for path in image_paths:
    name = os.path.basename(path)
    print(f"Annotating: {name}")
    boxes = annotate_one(path)
    save_yolo_label(name, boxes, img.shape[1], img.shape[0])

print("✅ 全部标注完成！已生成 YOLO 训练格式标签")