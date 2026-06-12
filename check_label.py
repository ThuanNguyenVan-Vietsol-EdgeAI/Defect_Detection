import cv2
import numpy as np
from pathlib import Path

IMG_DIR = r"C:\defect_detection\dataset_crop\images"
LABEL_DIR = r"C:\defect_detection\dataset_crop\labels"

SAVE_DIR = r"dataset_crop/check"

Path(SAVE_DIR).mkdir(exist_ok=True)

img_exts = {".jpg", ".jpeg", ".png", ".bmp"}

for img_path in Path(IMG_DIR).iterdir():

    if img_path.suffix.lower() not in img_exts:
        continue

    label_path = Path(LABEL_DIR) / f"{img_path.stem}.txt"

    img = cv2.imread(str(img_path))

    if img is None:
        continue

    H, W = img.shape[:2]

    if label_path.exists():

        lines = label_path.read_text().splitlines()

        for line in lines:

            parts = line.strip().split()

            if len(parts) < 7:
                continue

            cls_id = int(parts[0])

            coords = np.array(
                list(map(float, parts[1:])),
                dtype=np.float32
            ).reshape(-1, 2)

            # denormalize
            coords[:, 0] *= W
            coords[:, 1] *= H

            pts = coords.astype(np.int32)

            # tô polygon
            overlay = img.copy()

            cv2.fillPoly(
                overlay,
                [pts],
                (0, 255, 0)
            )

            img = cv2.addWeighted(
                overlay,
                0.4,
                img,
                0.6,
                0
            )

            # viền polygon
            cv2.polylines(
                img,
                [pts],
                True,
                (0, 255, 0),
                2
            )

    save_path = Path(SAVE_DIR) / img_path.name

    cv2.imwrite(str(save_path), img)

    print(f"Saved: {save_path}")

print("Done")