import cv2
import numpy as np

def convert_to_grayscale(frame: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

def smooth_image(gray_frame: np.ndarray, kernel_size: int = 5) -> np.ndarray:
    odd_kernel_size = kernel_size if kernel_size % 2 == 1 else kernel_size + 1
    return cv2.GaussianBlur(gray_frame, (odd_kernel_size, odd_kernel_size), 0)

def extract_right_lane_region(
    image: np.ndarray,
    top_y_ratio: float = 0.55,
    bottom_y_ratio: float = 0.92,
    top_left_x_ratio: float = 0.50,
    top_right_x_ratio: float = 0.85,
    bottom_left_x_ratio: float = 0.45,
    bottom_right_x_ratio: float = 0.98,
) -> np.ndarray:
    height, width = image.shape[:2]

    top_left = (int(width * top_left_x_ratio), int(height * top_y_ratio))
    top_right = (int(width * top_right_x_ratio), int(height * top_y_ratio))
    bottom_right = (int(width * bottom_right_x_ratio), int(height * bottom_y_ratio))
    bottom_left = (int(width * bottom_left_x_ratio), int(height * bottom_y_ratio))
    
    polygon_vertices = np.array(
        [[top_left, top_right, bottom_right, bottom_left]],
        dtype=np.int32,
    )
    
    mask = np.zeros_like(image)
    cv2.fillPoly(mask, polygon_vertices, 255)
    
    return cv2.bitwise_and(image, mask)