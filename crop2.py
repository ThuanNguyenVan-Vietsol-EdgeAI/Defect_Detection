import cv2
import numpy as np

img_path = r"IMI-Tech-32702599_4_20_11_24_20_375.PNG"   # ảnh của bạn
padding = 20

img = cv2.imread(img_path)

if img is None:
    raise ValueError("Không đọc được ảnh")

H, W = img.shape[:2]

# =========================
# 1. Saturation Channel
# =========================
hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
s_channel = hsv[:, :, 1]

blurred_s = cv2.GaussianBlur(s_channel, (7, 7), 0)

# =========================
# 2. Otsu Threshold
# =========================
_, mask = cv2.threshold(
    blurred_s,
    0,
    255,
    cv2.THRESH_BINARY + cv2.THRESH_OTSU
)

# =========================
# 3. Morphology
# =========================
kernel = cv2.getStructuringElement(
    cv2.MORPH_RECT,
    (15, 15)
)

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

mask = cv2.dilate(
    mask,
    kernel,
    iterations=1
)

# =========================
# 4. Contour + Convex Hull
# =========================
contours, _ = cv2.findContours(
    mask,
    cv2.RETR_EXTERNAL,
    cv2.CHAIN_APPROX_SIMPLE
)

if len(contours) == 0:
    print("Không tìm thấy vật thể")
    exit()

all_pts = np.vstack(contours)

hull = cv2.convexHull(all_pts)

x, y, w, h = cv2.boundingRect(hull)

# =========================
# 5. Crop
# =========================
x1 = max(0, x - padding)
y1 = max(0, y - padding)

x2 = min(W, x + w + padding)
y2 = min(H, y + h + padding)

crop = img[y1:y2, x1:x2]

# =========================
# 6. Debug
# =========================
debug = img.copy()

cv2.rectangle(
    debug,
    (x1, y1),
    (x2, y2),
    (0, 255, 0),
    3
)

cv2.imwrite("01_mask.png", mask)
cv2.imwrite("02_bbox.png", debug)
cv2.imwrite("03_crop.png", crop)

print(f"BBox: ({x1}, {y1}) -> ({x2}, {y2})")
print("Đã lưu:")
print("  01_mask.png")
print("  02_bbox.png")
print("  03_crop.png")