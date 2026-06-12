
import shutil
import random
from pathlib import Path

import cv2
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MplPolygon
from matplotlib.collections import PatchCollection

from config import (
    IMG_DIR, LABEL_DIR, CROP_DIR, OUTPUT_DIR,
    CLASS_NAMES, VAL_RATIO, SEED
)


def verify_labels(img_dir: str, label_dir: str, class_names: list) -> list:
   
    img_exts = {".jpg", ".jpeg", ".png", ".bmp"}
    all_imgs = [
        p for p in Path(img_dir).iterdir()
        if p.suffix.lower() in img_exts
        and (Path(label_dir) / (p.stem + ".txt")).exists()
    ]
    print(f"Tìm thấy {len(all_imgs)} ảnh có label")

    errors = []
    total_instances = 0

    for img_path in all_imgs:
        label_path = Path(label_dir) / (img_path.stem + ".txt")
        lines = [l.strip() for l in label_path.read_text().splitlines() if l.strip()]
        if not lines:
            continue
        for i, line in enumerate(lines):
            parts = line.split()
            cls_id = int(parts[0])
            coords = parts[1:]
            if len(coords) < 6:
                errors.append(f"{label_path.name} dòng {i+1}: cần >= 3 điểm, có {len(coords)//2}")
                continue
            if len(coords) % 2 != 0:
                errors.append(f"{label_path.name} dòng {i+1}: số tọa độ lẻ")
                continue
            vals = [float(v) for v in coords]
            if not all(0.0 <= v <= 1.0 for v in vals):
                errors.append(f"{label_path.name} dòng {i+1}: tọa độ ngoài [0,1]")
            if cls_id >= len(class_names):
                errors.append(f"{label_path.name} dòng {i+1}: class_id={cls_id} vượt số class")
            total_instances += 1

    if errors:
        print("LỖI LABEL:")
        for e in errors:
            print(f"  {e}")
        raise SystemExit("Sửa lỗi label trước khi tiếp tục.")

    print(f"Label hợp lệ — {total_instances} instances / {len(all_imgs)} ảnh")
    print(f"Trung bình {total_instances/len(all_imgs):.1f} lỗi/ảnh")
    return all_imgs


def split_dataset(all_imgs: list, label_dir: str, output_dir: str,
                  val_ratio: float = 0.2, seed: int = 42) -> tuple:
    
    random.seed(seed)
    imgs = all_imgs.copy()
    random.shuffle(imgs)

    n_val      = max(1, int(len(imgs) * val_ratio))
    val_imgs   = imgs[:n_val]
    train_imgs = imgs[n_val:]
    print(f"Train: {len(train_imgs)} | Val: {len(val_imgs)}")

    for split in ["train", "val"]:
        (Path(output_dir) / "images" / split).mkdir(parents=True, exist_ok=True)
        (Path(output_dir) / "labels" / split).mkdir(parents=True, exist_ok=True)

    def copy_pair(img_path: Path, split: str):
        shutil.copy2(img_path,
                     Path(output_dir) / "images" / split / img_path.name)
        src_lbl = Path(label_dir) / (img_path.stem + ".txt")
        shutil.copy2(src_lbl,
                     Path(output_dir) / "labels" / split / src_lbl.name)

    for p in train_imgs: copy_pair(p, "train")
    for p in val_imgs:   copy_pair(p, "val")
    print(f"Đã copy vào {output_dir}/")
    return train_imgs, val_imgs


def create_yaml(output_dir: str, class_names: list) -> str:
   
    yaml_content = f"""path: {Path(output_dir).resolve().as_posix()}
train: images/train
val:   images/val

nc: {len(class_names)}
names: {class_names}
"""
    yaml_path = Path(output_dir) / "data.yaml"
    yaml_path.write_text(yaml_content)
    print(f"Tạo {yaml_path}:")
    print(yaml_content)
    return str(yaml_path)


def visualize_labels(img_dir: str, label_dir: str, n: int = 3):
    
    img_paths = [p for p in Path(img_dir).iterdir()
                 if p.suffix.lower() in {".jpg",".jpeg",".png",".bmp"}][:n]
    if not img_paths:
        print("Không tìm thấy ảnh để visualize")
        return

    fig, axes = plt.subplots(1, len(img_paths), figsize=(6 * len(img_paths), 5))
    if len(img_paths) == 1:
        axes = [axes]

    for ax, img_path in zip(axes, img_paths):
        img = cv2.imread(str(img_path))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w = img.shape[:2]
        label_path = Path(label_dir) / (img_path.stem + ".txt")
        lines = [l.strip() for l in label_path.read_text().splitlines() if l.strip()]
        ax.imshow(img)
        patches = []
        for line in lines:
            parts = list(map(float, line.split()))
            pts = np.array(parts[1:]).reshape(-1, 2)
            pts[:, 0] *= w
            pts[:, 1] *= h
            patches.append(MplPolygon(pts, closed=True))
        col = PatchCollection(patches, alpha=0.3, facecolor="lime",
                              edgecolor="lime", linewidth=1.5)
        ax.add_collection(col)
        ax.set_title(f"{img_path.name}\n{len(lines)} defects", fontsize=10)
        ax.axis("off")

    plt.tight_layout()
    plt.savefig("label_check.png", dpi=100, bbox_inches="tight")
    plt.show()
    print("Lưu label_check.png")


if __name__ == "__main__":
    # Dùng ảnh crop nếu đã crop, ngược lại dùng ảnh gốc
    use_crop = Path(CROP_DIR).exists() and any(Path(CROP_DIR).iterdir())
    src_img   = f"{CROP_DIR}/images" if use_crop else IMG_DIR
    src_label = f"{CROP_DIR}/labels" if use_crop else LABEL_DIR
    print(f"Source: {'crop' if use_crop else 'gốc'} — {src_img}")

    all_imgs = verify_labels(src_img, src_label, CLASS_NAMES)
    train_imgs, val_imgs = split_dataset(all_imgs, src_label, OUTPUT_DIR, VAL_RATIO, SEED)
    yaml_path = create_yaml(OUTPUT_DIR, CLASS_NAMES)
    visualize_labels(f"{OUTPUT_DIR}/images/train",
                     f"{OUTPUT_DIR}/labels/train", n=3)
    print("\nPreprocessing xong!")
    print(f"YAML: {yaml_path}")
