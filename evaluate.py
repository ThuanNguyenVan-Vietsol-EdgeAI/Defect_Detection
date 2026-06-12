# evaluate.py

import glob
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from config import (
    PROJECT, EXP_NAME, OUTPUT_DIR,
    CONF, IOU, LABEL_MAP
)

BEST_WEIGHTS = r"C:\demo_defect_detection\runs\segment\runs\metal_seg\exp1\weights\best.pt"
YAML_PATH    = f"{OUTPUT_DIR}/data.yaml"


def evaluate_model(weights_path: str, yaml_path: str) -> dict:
    
    model   = YOLO(weights_path)
    metrics = model.val(data=yaml_path, device="cpu")

    result = {
        "box_map50": metrics.box.map50,
        "box_map"  : metrics.box.map,
        "box_p"    : metrics.box.mp,
        "box_r"    : metrics.box.mr,
    }

    print("\n" + "="*40)
    print("EVALUATION RESULTS")
    print("="*40)
    print(f"{'mAP50':<15} {result['box_map50']:>8.4f}")
    print(f"{'mAP50-95':<15} {result['box_map']:>8.4f}")
    print(f"{'Precision':<15} {result['box_p']:>8.4f}")
    print(f"{'Recall':<15} {result['box_r']:>8.4f}")
    print("="*40)
    return result


def predict_val(weights_path: str, val_img_dir: str,
                conf: float = 0.25, iou: float = 0.45,
                project: str = "runs/metal_seg",
                name: str = "predict_val") -> list:
    
    model      = YOLO(weights_path)
    val_images = glob.glob(f"{val_img_dir}/*")
    print(f"\nPredict {len(val_images)} ảnh val (conf={conf}, iou={iou})")

    results = model.predict(
        source       = val_images,
        conf         = conf,
        iou          = iou,
        max_det      = 300,
        agnostic_nms = True,
        device       = "cpu",
        save         = True,
        save_conf    = True,
        project      = project,
        name         = name,
    )

    print("\n" + "="*50)
    total = 0
    for r in results:
        img_name = Path(r.path).name
        n_det    = len(r.boxes) if r.boxes is not None else 0
        total   += n_det

        if n_det == 0:
            print(f"{img_name}: không phát hiện defect")
            continue

        print(f"\n{img_name}: {n_det} defect(s)")
        for i, box in enumerate(r.boxes):
            cls_id = int(box.cls)
            conf_v = float(box.conf)
            label  = LABEL_MAP.get(r.names[cls_id], r.names[cls_id])
            area   = float(r.masks.data[i].sum()) / r.masks.data[i].numel() * 100
            print(f"  [{i+1}] {label}, conf={conf_v:.2f}, mask_area={area:.2f}%")

    print(f"\nTổng: {total} defects / {len(val_images)} ảnh")
    print(f"Kết quả: {project}/{name}/")
    return results


if __name__ == "__main__":
    for path in [BEST_WEIGHTS, YAML_PATH]:
        if not Path(path).exists():
            raise FileNotFoundError(f"Không tìm thấy {path}")

    evaluate_model(BEST_WEIGHTS, YAML_PATH)

    predict_val(
        weights_path = BEST_WEIGHTS,
        val_img_dir  = f"{OUTPUT_DIR}/images/val",
        conf         = CONF,
        iou          = IOU,
        project      = PROJECT,
        name         = "predict_val",
    )
