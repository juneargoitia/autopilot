import cv2
import numpy as np

def detect_edges(
    roi_image: np.ndarray,
    low_threshold: int = 50,
    high_threshold: int = 150,
) -> np.ndarray:
    return cv2.Canny(roi_image, low_threshold, high_threshold)

def detect_line_segments(
    edge_image: np.ndarray,
    rho_resolution: float = 1.0,
    theta_resolution: float = np.pi / 180.0,
    accumulator_threshold: int = 25,
    min_line_length: int = 25,
    max_line_gap: int = 20,
) -> np.ndarray | None:
    return cv2.HoughLinesP(
        edge_image,
        rho=rho_resolution,
        theta=theta_resolution,
        threshold=accumulator_threshold,
        minLineLength=min_line_length,
        maxLineGap=max_line_gap,
    )

def filter_right_lane_candidates(
    segments: np.ndarray | None,
    min_abs_slope: float = 0.25,
    max_abs_slope: float = 3.0,
) -> list[tuple[int, int, int, int, float]]:
    if segments is None:
        return []
    
    candidates: list[tuple[int, int, int, int, float]] = []
    
    for segment in segments:
        flattened_segment = np.asarray(segment).reshape(-1)
        if flattened_segment.size < 4:
            continue

        x1, y1, x2, y2 = flattened_segment[:4]
        delta_x = x2 - x1
        delta_y = y2 - y1
        
        if abs(delta_x) < 1e-6:
            continue
        
        slope = delta_y / delta_x
        
        if abs(slope) < min_abs_slope or abs(slope) > max_abs_slope:
            continue
        
        candidates.append((int(x1), int(y1), int(x2), int(y2), slope))
    return candidates