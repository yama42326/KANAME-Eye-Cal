import cv2
import json
import sys
import argparse
import numpy as np


def main():
    parser = argparse.ArgumentParser(description="Edge PC Warp & Stream Node (GStreamer RTSP Source)")
    parser.add_argument("--camera_id", type=int, required=True, help="Camera ID (1 to 14)")
    parser.add_argument("--source", type=str, default="rtsp://192.168.10.233:8554/stream1", help="RTSP stream URL")
    parser.add_argument("--display", action="store_true", help="Enable local OpenCV preview window")
    args = parser.parse_args()

    config_path = "camera_transform_config.json"
    try:
        with open(config_path, "r", encoding="utf-8") as f:
            config = json.load(f)
    except FileNotFoundError:
        print(f"Error: {config_path} が見つかりません。設定ファイルを配置してください。")
        sys.exit(1)

    cam_config = None
    for cam in config["cameras"]:
        if cam["camera_id"] == args.camera_id:
            cam_config = cam
            break

    if cam_config is None:
        print(f"Error: Camera ID {args.camera_id} の設定が {config_path} に存在しません。")
        sys.exit(1)

    M_local = np.array(cam_config["local_homography_matrix"], dtype=np.float64)
    out_w = cam_config["output_width"]
    out_h = cam_config["output_height"]

    print(f"=== Camera {args.camera_id} Edge Node (GStreamer RTSP Mode) ===")
    print(f"Source RTSP: {args.source}")
    print(f"Target Output Size: {out_w} x {out_h}")

    # GStreamerパイプライン（ハードウェアデコード活用例：nvv4l2decoder / 汎用：rtspsrc）
    # 低遅延化のために latency=0 を指定
    gst_pipeline = (
        f"rtspsrc location={args.source} latency=0 drop-on-latency=true ! "
        "rtph264depay ! h264parse ! nvv4l2decoder ! "
        "nvvidconv ! video/x-raw, format=BGRx ! videoconvert ! "
        "video/x-raw, format=BGR ! appsink drop=true sync=false"
    )

    # Jetson環境以外などでGStreamerパイプラインが通らない場合は通常のURL指定にフォールバック可能ですが、
    # 高速化のために上記パイプラインを使用しています。
    cap = cv2.VideoCapture(gst_pipeline, cv2.CAP_GSTREAMER)
    if not cap.isOpened():
        print("GStreamerパイプラインでのオープンに失敗しました。標準のRTSPバックエンドで再試行します...")
        cap = cv2.VideoCapture(args.source, cv2.CAP_FFMPEG)

    if not cap.isOpened():
        print(f"Error: RTSPストリームを開けませんでした: {args.source}")
        sys.exit(1)

    try:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                print("フレームの取得に失敗しました。再接続を試みます...")
                # 必要に応じてここで再接続ロジックを実装
                continue

            # 2160x3840入力から直接ワープ・切り出しを実行
            warped_frame = cv2.warpPerspective(frame, M_local, (out_w, out_h))

            # デバッグ用プレビュー表示
            if args.display:
                preview_h = 900
                preview_w = int(out_w * (preview_h / out_h))
                preview = cv2.resize(warped_frame, (preview_w, preview_h))
                
                cv2.imshow(f"Edge Node - Camera {args.camera_id}", preview)
                if (cv2.waitKey(1) & 0xFF) == ord('q'):
                    break

    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

