import cv2
import numpy as np
from pathlib import Path

IMG_DIR = r"C:\defect_detection\data\images"
LABEL_DIR = r"C:\defect_detection\data\labels"

OUT_IMG_DIR = r"dataset_crop/images"
OUT_LABEL_DIR = r"dataset_crop/labels"

MARGIN = 20

Path(OUT_IMG_DIR).mkdir(parents=True, exist_ok=True)
Path(OUT_LABEL_DIR).mkdir(parents=True, exist_ok=True)


def crop_and_update_label(img_path, label_path,
                          out_img_path, out_label_path):

    img = cv2.imread(str(img_path))

    if img is None:
        print(f"Cannot read {img_path}")
        return

    H_old, W_old = img.shape[:2]

    # ==========================================
    # HSV threshold (đúng theo code của bạn)
    # ==========================================
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    lower = np.array([10, 20, 20])
    upper = np.array([45, 255, 255])

    mask = cv2.inRange(hsv, lower, upper)

    kernel = np.ones((5, 5), np.uint8)

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        kernel
    )

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_OPEN,
        kernel
    )

    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    if len(contours) == 0:
        print(f"No contour: {img_path.name}")
        return

    cnt = max(contours, key=cv2.contourArea)

    x, y, w, h = cv2.boundingRect(cnt)

    # ==========================================
    # Crop
    # ==========================================
    x1 = max(0, x - MARGIN)
    y1 = max(0, y - MARGIN)

    x2 = min(W_old, x + w + MARGIN)
    y2 = min(H_old, y + h + MARGIN)

    crop = img[y1:y2, x1:x2]

    H_new, W_new = crop.shape[:2]

    cv2.imwrite(str(out_img_path), crop)

    # ==========================================
    # Nếu không có label
    # ==========================================
    if not label_path.exists():
        return

    # ==========================================
    # Update YOLO Segmentation Label
    # ==========================================
    new_lines = []

    for line in label_path.read_text().splitlines():

        parts = line.strip().split()

        if len(parts) < 3:
            continue

        cls_id = parts[0]

        coords = np.array(
            list(map(float, parts[1:])),
            dtype=np.float32
        ).reshape(-1, 2)

        # denormalize
        coords[:, 0] *= W_old
        coords[:, 1] *= H_old

        # dịch theo crop
        coords[:, 0] -= x1
        coords[:, 1] -= y1

        # normalize lại
        coords[:, 0] /= W_new
        coords[:, 1] /= H_new

        coords[:, 0] = np.clip(coords[:, 0], 0, 1)
        coords[:, 1] = np.clip(coords[:, 1], 0, 1)

        coord_str = " ".join(
            f"{x:.6f} {y:.6f}"
            for x, y in coords
        )

        new_lines.append(
            f"{cls_id} {coord_str}"
        )

    Path(out_label_path).write_text(
        "\n".join(new_lines)
    )


# ==========================================
# Run folder
# ==========================================
img_exts = {".jpg", ".jpeg", ".png", ".bmp"}

for img_path in Path(IMG_DIR).iterdir():

    if img_path.suffix.lower() not in img_exts:
        continue

    label_path = Path(LABEL_DIR) / f"{img_path.stem}.txt"

    out_img_path = Path(OUT_IMG_DIR) / img_path.name
    out_label_path = Path(OUT_LABEL_DIR) / f"{img_path.stem}.txt"

    crop_and_update_label(
        img_path,
        label_path,
        out_img_path,
        out_label_path
    )

    print(f"Done: {img_path.name}")

print("Finished")