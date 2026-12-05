from pathlib import Path
import cv2


def run_lane_follower(video_path: Path, window_name: str = "Lane Follower") -> None:
    video_capture = cv2.VideoCapture(str(video_path))
    if not video_capture.isOpened():
        raise FileNotFoundError(f"Could not open video file: {video_path}")

    try:
        while True:
            has_frame, frame = video_capture.read()
            if not has_frame:
                break

            cv2.imshow(window_name, frame)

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