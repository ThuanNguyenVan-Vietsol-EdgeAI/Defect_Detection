# config parameters

# ── Đường dẫn gốc
IMG_DIR    = r"C:\defect_detection\data\images"          # ảnh gốc
LABEL_DIR  = r"C:\defect_detection\data\labels"          # label .txt từ anylabeling
CROP_DIR   = r"C:\defect_detection\dataset_crop" # ảnh + label sau khi crop vật
OUTPUT_DIR = "dataset"         # dataset chuẩn YOLO sau khi split

# ── Dataset 
CLASS_NAMES = ["NG"]           # tên class
VAL_RATIO   = 0.2              # 20% dùng cho val
SEED        = 42               # random seed để split nhất quán


CROP_PADDING = 20              # padding (px) xung quanh vật khi crop

# ── Training 
MODEL       = "yolov8n-seg.pt" # pretrained model
EPOCHS      = 300              # số epoch
BATCH       = 4                # batch size (giảm nếu thiếu RAM)
IMGSZ       = 640              # kích thước ảnh đầu vào
PROJECT     = "runs/metal_seg" # thư mục lưu kết quả train
EXP_NAME    = "exp1"           # tên experiment

# ── Inference 
CONF        = 0.65             # confidence threshold
IOU         = 0.45             # iou threshold NMS
LABEL_MAP   = {"NG": "NG"}     # mapping tên class khi hiển thị
                               # ví dụ: {"NG": "Defect"} nếu muốn đổi

PX_PER_MM = 100.7303
