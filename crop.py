import cv2
import numpy as np

# Đọc ảnh
img = cv2.imread(r"C:\defect_detection\sg\IMI-Tech-32702577_6_12_10_10_7_373.PNG")

# Chuyển sang HSV
hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

# Tách vật thể màu vàng đồng
lower = np.array([10, 20, 20])
upper = np.array([45, 255, 255])

mask = cv2.inRange(hsv, lower, upper)

# Loại bỏ nhiễu
kernel = np.ones((5, 5), np.uint8)
mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

# Tìm contour lớn nhất
contours, _ = cv2.findContours(
    mask,
    cv2.RETR_EXTERNAL,
    cv2.CHAIN_APPROX_SIMPLE
)

if len(contours) > 0:

    cnt = max(contours, key=cv2.contourArea)

    x, y, w, h = cv2.boundingRect(cnt)

    margin = 20

    x1 = max(0, x - margin)
    y1 = max(0, y - margin)

    x2 = min(img.shape[1], x + w + margin)
    y2 = min(img.shape[0], y + h + margin)

    crop = img[y1:y2, x1:x2]

    print(f"Bounding Box: ({x1}, {y1}) -> ({x2}, {y2})")
    print(f"Crop size: {crop.shape}")

    # ==========================
    # Debug images
    # ==========================

    # 01. Mask
    cv2.imwrite("01_mask.png", mask)

    # 02. Bounding Box
    bbox_img = img.copy()

    cv2.rectangle(
        bbox_img,
        (x1, y1),
        (x2, y2),
        (0, 255, 0),
        3
    )

    cv2.imwrite("02_bbox.png", bbox_img)

    # 03. Crop
    cv2.imwrite("03_crop.png", crop)

    # # Hiển thị
    # cv2.imshow("01_mask", mask)
    # cv2.imshow("02_bbox", bbox_img)
    # cv2.imshow("03_crop", crop)

    # cv2.waitKey(0)
    # cv2.destroyAllWindows()

else:
    print("Khong tim thay vat the")