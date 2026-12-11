import cv2
import json
import sys
import argparse
import numpy as np


def main():
    parser = argparse.ArgumentParser(description="Edge PC Warp & Stream Node (MP4 Source)")
    parser.add_argument("--camera_id", type=int, required=True, help="Camera ID (1 to 14)")
    parser.add_argument("--source", type=str, required=True, help="Path to MP4 file")
    parser.add_argument("--display", action="store_true", help="Enable local OpenCV preview window")
    parser.add_argument("--loop", action="store_true", help="Loop the video playback")
    args = parser.parse_args()

    # 1. サーバーから共有された設定ファイルをロード
    config_path = "camera_transform_config.json"
    try:
        with open(config_path, "r", encoding="utf-8") as f:
            config = json.load(f)
    except FileNotFoundError:
        print(f"Error: {config_path} が見つかりません。設定ファイルを配置してください。")
        sys.exit(1)

    # 2. 自身のカメラIDに対応するパラメータを抽出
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

    print(f"=== Camera {args.camera_id} Edge Node (MP4 Mode) ===")
    print(f"Source Video: {args.source}")
    print(f"Target Output Size: {out_w} x {out_h}")

    # 3. 動画ファイルのオープン
    cap = cv2.VideoCapture(args.source)
    if not cap.isOpened():
        print(f"Error: MP4ファイルを開けませんでした: {args.source}")
        sys.exit(1)

    try:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                if args.loop:
                    print("動画の終端に達しました。先頭に戻します。")
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                else:
                    print("動画の再生が終了しました。")
                    break

            # 4. 2160x3840（または動画の解像度）の入力から直接ワープ・切り出しを実行
            warped_frame = cv2.warpPerspective(frame, M_local, (out_w, out_h))

            # デバッグ用プレビュー表示
            if args.display:
                # 画面サイズに合わせて縮小して表示 (例: 高さを 900px にスケーリング)
                preview_h = 900
                preview_w = int(out_w * (preview_h / out_h))
                preview = cv2.resize(warped_frame, (preview_w, preview_h))
                
                cv2.imshow(f"Edge Node - Camera {args.camera_id}", preview)
                
                # 'q' キーで終了、スペースキーで一時停止（ウェイト 30ms）
                key = cv2.waitKey(30) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord(' '):
                    while True:
                        if (cv2.waitKey(30) & 0xFF) == ord(' '):
                            break

    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

