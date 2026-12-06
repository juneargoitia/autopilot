from pathlib import Path
import cv2
import numpy as np
from preprocessing import (
    convert_to_grayscale,
    extract_right_lane_region,
    smooth_image,
)
from line_detection import (
    detect_edges,
    detect_line_segments,
    filter_right_lane_candidates,
)


def draw_candidate_segments(
    edge_image: np.ndarray,
    candidates: list[tuple[int, int, int, int, float]],
) -> cv2.typing.MatLike:
    display_image = cv2.cvtColor(edge_image, cv2.COLOR_GRAY2BGR)
    for x1, y1, x2, y2, _ in candidates:
        cv2.line(display_image, (x1, y1), (x2, y2), (0, 255, 0), 2)
    return display_image

def run_lane_follower(video_path: Path, window_name: str = "Lane Follower") -> None:
    video_capture = cv2.VideoCapture(str(video_path))
    if not video_capture.isOpened():
        raise FileNotFoundError(f"Could not open video file: {video_path}")

    try:
        while True:
            has_frame, frame = video_capture.read()
            if not has_frame:
                break
            
            gray_frame = convert_to_grayscale(frame)
            smoothed_frame = smooth_image(gray_frame, kernel_size=5)
            roi_frame = extract_right_lane_region(smoothed_frame)
            edges_frame = detect_edges(roi_frame)
            raw_segments = detect_line_segments(edges_frame)
            candidates = filter_right_lane_candidates(raw_segments)
            preview_frame = draw_candidate_segments(edges_frame, candidates)

            cv2.imshow(window_name, roi_frame)

            pressed_key = cv2.waitKey(25) & 0xFF
            if pressed_key == ord("q"):
                break
    finally:
        video_capture.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent.parent
    default_video_path = project_root / "data" / "PracticaAutopilot.mp4"
    run_lane_follower(default_video_path)