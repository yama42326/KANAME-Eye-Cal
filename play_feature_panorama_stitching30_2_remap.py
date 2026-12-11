import json
import sys
import time
import cv2
import numpy as np


def main():
    if len(sys.argv) < 2:
        print("Usage: python apply_remap_rtsp.py <camera_id>")
        print("Example: python apply_remap_rtsp.py 1  (or 14)")
        sys.exit(1)

    input_arg = sys.argv[1]
    try:
        cam_id = int(input_arg)
    except ValueError:
        print(f"Error: Invalid camera ID '{input_arg}'. Please use a number like 1.")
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
    
    crop_x_min = cam_config.get("crop_x_min", 0)
    crop_x_max = cam_config.get("crop_x_max", output_w)

    ex_w = crop_x_max - crop_x_min
    ex_h = output_h

    xs = np.arange(crop_x_min, crop_x_max, dtype=np.float32)
    ys = np.arange(0, output_h, dtype=np.float32)
    xx, yy = np.meshgrid(xs, ys)

    M_inv = np.linalg.inv(M_local)
    points_dest = np.stack([xx.ravel(), yy.ravel(), np.ones_like(xx).ravel()], axis=0)
    points_src = M_inv @ points_dest

    map_x = (points_src[0, :] / points_src[2, :]).reshape(ex_h, ex_w).astype(np.float32)
    map_y = (points_src[1, :] / points_src[2, :]).reshape(ex_h, ex_w).astype(np.float32)

    rtsp_url = f"rtsp://192.168.10.148:554/cvcam/{cam_code}/stream1"
    
    gstreamer_pipeline = (
        f"rtspsrc location={rtsp_url} protocols=tcp latency=100 ! "
        "rtph265depay ! h265parse ! nvv4l2decoder ! "
        "tee name=t t. ! queue ! nvvidconv ! "
        "video/x-raw, format=BGRx ! appsink sync=false drop=true max-buffers=1"
    )

    print(f"Connecting to Camera {cam_code} (ID: {cam_id}) via GStreamer (NVIDIA HW Decode)...")
    print(f"RTSP URL: {rtsp_url}")

    cap = cv2.VideoCapture(gstreamer_pipeline, cv2.CAP_GSTREAMER)

    if not cap.isOpened():
        print("Error: Failed to open video stream with GStreamer pipeline.")
        sys.exit(1)

    print(f"Exclusive Crop Size: {ex_w}x{ex_h}")
    print("Display Size: 720 x 1280 (Width x Height)")
    print("Press 'q' to exit.")

    prev_time = time.time()
    fps = 0.0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            print("Warning: Failed to grab frame or stream ended. Retrying...")
            continue

        if frame.ndim == 3 and frame.shape[2] == 4:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)

        exclusive_frame = cv2.remap(frame, map_x, map_y, cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT)
        #exclusive_frame = cv2.remap(frame, map_x, map_y, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT)
        
        display_frame = cv2.resize(exclusive_frame, (720, 1280))

        current_time = time.time()
        time_diff = current_time - prev_time
        if time_diff > 0:
            current_fps = 1.0 / time_diff
            fps = (fps * 0.9 + current_fps * 0.1) if fps > 0 else current_fps
        prev_time = current_time

        cv2.putText(
            display_frame, 
            f"FPS: {fps:.1f}", 
            (30, 60), 
            cv2.FONT_HERSHEY_SIMPLEX, 
            1.2, 
            (0, 255, 0), 
            3, 
            cv2.LINE_AA
        )
        
        cv2.imshow(f"Camera {cam_code} - Remap Exclusive", display_frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

