# train.py

from pathlib import Path
from ultralytics import YOLO

from config import (
    MODEL, EPOCHS, BATCH, IMGSZ,
    PROJECT, EXP_NAME, OUTPUT_DIR
)


def train_model(
    yaml_path: str,
    model_name: str = "yolov8n-seg.pt",
    epochs: int = 300,
    batch: int = 4,
    imgsz: int = 640,
    project: str = "runs/metal_seg",
    name: str = "exp1"
) -> YOLO:
    
    model = YOLO(model_name)
    print(f"Model    : {model_name}")
    print(f"Epochs   : {epochs}")
    print(f"Data     : {yaml_path}")
    print(f"Output   : {project}/{name}/")
    print(f"Ước tính : {epochs * 0.2:.0f}–{epochs * 0.3:.0f} phút trên CPU\n")

    model.train(
        data     = yaml_path,
        epochs   = epochs,
        batch    = batch,
        imgsz    = imgsz,
        patience = 0,           # tắt early stopping
        device   = "cpu",
        workers  = 0,           # Windows cần workers=0
        project  = project,
        name     = name,
        exist_ok = True,

        # Augmentation — an toàn với polygon label
        hsv_v      = 0.5,
        hsv_s      = 0.4,
        flipud     = 0.3,
        fliplr     = 0.5,
        scale      = 0.3,
        mosaic     = 0.0,       # TẮT — lệch polygon
        degrees    = 0.0,       # TẮT — lệch polygon
        copy_paste = 0.0,       # TẮT — phụ thuộc mosaic

        # Optimizer
        optimizer    = "AdamW",
        lr0          = 0.001,
        weight_decay = 0.0005,

        val   = True,
        save  = True,
        plots = True,           # sinh results.png, confusion_matrix.png
    )

    best = f"{project}/{name}/weights/best.pt"
    print(f"\nTraining xong! Best model: {best}")
    return model


if __name__ == "__main__":
    yaml_path = str(Path(OUTPUT_DIR) / "data.yaml")
    if not Path(yaml_path).exists():
        raise FileNotFoundError(f"Không tìm thấy {yaml_path} — chạy preprocess.py trước")

    train_model(
        yaml_path  = yaml_path,
        model_name = MODEL,
        epochs     = EPOCHS,
        batch      = BATCH,
        imgsz      = IMGSZ,
        project    = PROJECT,
        name       = EXP_NAME,
    )
