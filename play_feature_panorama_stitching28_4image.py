import json
import sys
import cv2
import numpy as np


def main():
    if len(sys.argv) < 2:
        print("Usage: python apply_homography_rtsp.py <camera_code>")
        print("Example: python apply_homography_rtsp.py 1  (or 0101)")
        sys.exit(1)

    input_arg = sys.argv[1]
    try:
        cam_id = int(input_arg)
    except ValueError:
        print(f"Error: Invalid camera code '{input_arg}'. Please use a number like 1 or 0101.")
        sys.exit(1)

    cam_code = f"{cam_id+100:04d}"

    config_path = "camera_transform_config.json"
    try:
        with open(config_path, "r", encoding="utf-8") as f:
            config = json.load(f)
    except FileNotFoundError:
        print(f"Error: {config_path} not found. Please run the calibration script first.")
        sys.exit(1)

    cam_config = None
    for cam in config["cameras"]:
        if cam["camera_id"] == cam_id:
            cam_config = cam
            break

    if cam_config is None:
        print(f"Error: camera_id {cam_id} (code: {cam_code}) not found in {config_path}.")
        sys.exit(1)

    M_local = np.array(cam_config["local_homography_matrix"], dtype=np.float64)
    output_w = cam_config["output_width"]
    output_h = cam_config["output_height"]

    rtsp_url = f"rtsp://192.168.10.148:554/cvcam/{cam_code}/stream1"
    #rtsp_url = f"rtsp://192.168.10.148:554/cvcam/0101/stream1"
    
    gstreamer_pipeline = (
        f"rtspsrc location={rtsp_url} latency=100 drop-on-latency=true ! "
        "rtph265depay ! h265parse ! decodebin ! "
        "videoconvert ! video/x-raw, format=BGR ! appsink"
    )

    gstreamer_pipeline = f"rtspsrc location={rtsp_url} protocols=tcp latency=100 ! rtph265depay ! h265parse ! nvv4l2decoder ! tee name=t t. ! queue ! nvvidconv ! video/x-raw, format=BGRx ! appsink sync=false drop=true max-buffers=1"


    print(f"Connecting to Camera {cam_code} (ID: {cam_id}) via GStreamer (H.265)...")
    print(f"RTSP URL: {rtsp_url}")

    cap = cv2.VideoCapture(gstreamer_pipeline, cv2.CAP_GSTREAMER)

    if not cap.isOpened():
        print("Error: Failed to open video stream with GStreamer pipeline. Trying standard backend...")
        cap = cv2.VideoCapture(rtsp_url)
        if not cap.isOpened():
            print("Error: Failed to open RTSP stream completely.")
            sys.exit(1)

    print(f"Target Output Resolution: {output_w}x{output_h}")
    print("Display Size: 1280 x 720")
    print("Press 'q' to exit.")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            print("Warning: Failed to grab frame or stream ended. Retrying...")
            continue

        warped_frame = cv2.warpPerspective(frame, M_local, (output_w, output_h))
        
        # 表示用に 1280 x 720 にリサイズ
        display_frame = cv2.resize(warped_frame, (720, 1280))
        
        cv2.imshow(f"Camera {cam_code} - Warped", display_frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

