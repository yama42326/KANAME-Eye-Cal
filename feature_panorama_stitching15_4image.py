import numpy as np
import cv2

np.set_printoptions(suppress=True)

def estimate_horizontal_shift(img1, img2, y_limit_ratio=2/3):
    """隣接する2つのカメラ映像から純粋な水平方向の移動量 (dx) のみを高精度に推定する"""
    h, w = img1.shape[:2]
    
    # 特徴量抽出（低コントラストな領域でも検出しやすいよう閾値を調整）
    sift = cv2.SIFT_create(contrastThreshold=0.01)
    gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)
    
    kp1, des1 = sift.detectAndCompute(gray1, None)
    kp2, des2 = sift.detectAndCompute(gray2, None)
    
    # 領域制限：右カメラの右端10% と 左カメラの左端10%（上から2/3以内）
    margin_x = w * 0.1
    max_y = h * y_limit_ratio
    
    idx1, des1_f = [], []
    for i, p in enumerate(kp1):
        if p.pt[1] <= max_y and p.pt[0] >= (w - margin_x):
            idx1.append(p)
            des1_f.append(des1[i])
            
    idx2, des2_f = [], []
    for i, p in enumerate(kp2):
        if p.pt[1] <= max_y and p.pt[0] <= margin_x:
            idx2.append(p)
            des2_f.append(des2[i])
            
    if len(des1_f) < 2 or len(des2_f) < 2:
        return 0.0 # マッチ点がない場合はデフォルトの幅分移動とする

    des1_f = np.array(des1_f, dtype=des1.dtype)
    des2_f = np.array(des2_f, dtype=des2.dtype)
    
    # 相互ベストマッチ（Ratio Test）
    bf = cv2.BFMatcher(cv2.NORM_L2)
    knn12 = bf.knnMatch(des1_f, des2_f, k=2)
    good12 = {m.queryIdx: m for m, n in knn12 if len(m) >= 2 and m.distance < 0.6 * n.distance}
    
    knn21 = bf.knnMatch(des2_f, des1_f, k=2)
    good21 = {m.queryIdx: m for m, n in knn21 if len(m) >= 2 and m.distance < 0.6 * n.distance}
    
    good_matches = [m for qidx, m in good12.items() if m.trainIdx in good21 and good21[m.trainIdx].trainIdx == qidx]
    
    if len(good_matches) < 2:
        return float(w) # フォールバックとして画像の幅分ずらす

    pts1 = np.float64([idx1[m.queryIdx].pt for m in good_matches])
    pts2 = np.float64([idx2[m.trainIdx].pt for m in good_matches])
    
    # 水平方向の差分（dx）のメディアンを求めてロバストにする
    dxs = pts2[:, 0] + (w - pts1[:, 0]) # 重なりを考慮した相対的な横方向の移動距離
    # 単純にピクセル差分を見る場合：
    displacements = pts2[:, 0] - pts1[:, 0]
    
    # RANSAC的なメディアンフィルタリング
    dx_median = np.median(displacements)
    return dx_median

def create_clean_panorama():
    # 14台分の画像パス（必要に応じて拡張）
    image_paths = [f'./data/01{i:02d}_frame100.jpg' for i in range(1, 15)]
    
    images = []
    for p in image_paths:
        img = cv2.imread(p)
        if img is None:
            # テスト用にファイルが存在しない場合はダミー（2160x3840）を想定するかエラー処理
            raise FileNotFoundError(f"Image not found: {p}")
        # 強制的に 縦3840、横2160 にリサイズ・確認
        if img.shape[0] != 3840 or img.shape[1] != 2160:
            img = cv2.resize(img, (2160, 3840))
        images.append(img)

    num_imgs = len(images)
    h, w = 3840, 2160
    
    # 各カメラ間の水平方向のオフセット（dx）を計算
    shifts = [0.0]
    for i in range(num_imgs - 1):
        print(f"Calculating shift between Camera 01{i+1:02d} and 01{i+2:02d}...")
        dx = estimate_horizontal_shift(images[i], images[i+1])
        # 重なり具合に応じた実効的な配置間隔（例: 画像幅 w から重なり分を引く、またはマッチング結果の dx を利用）
        # ここではカメラの実際の配置ピッチ（w + dx など、または検出されたオフセット）を適用
        step_x = w + dx if dx < 0 else w # 簡易的な調整
        shifts.append(shifts[-1] + w + dx) # 累積位置

    # 全体のパノラマキャンバスのサイズを決定（高さは固定で3840、横幅は累積位置の最大値 + w）
    total_width = int(w * num_imgs) # 簡易的に並べる場合、または累積シフトの最大値
    # 正確な配置位置を計算
    x_offsets = [0]
    current_x = 0
    for i in range(num_imgs - 1):
        dx = estimate_horizontal_shift(images[i], images[i+1])
        # カメラ間のオーバーラップを考慮した進み幅 (例: w - 重なりピクセル)
        # 安定して並べるため、各カメラの横幅基準で累積配置する
        current_x += int(w + dx)
        x_offsets.append(current_x)

    # 最小値が0になるようにオフセットを正規化
    min_x = min(x_offsets)
    x_offsets = [x - min_x for x in x_offsets]
    total_width = max([x + w for x in x_offsets])

    # 最終パノラマ画像の作成（高さ 3840 固定、上下の凸凹が完全になくなる）
    panorama = np.zeros((3840, total_width, 3), dtype=np.uint8)
    
    for i, img in enumerate(images):
        x_pos = x_offsets[i]
        # 縦方向（Y軸）は一切傾きや変形をさせず、完全に揃えて貼り付ける
        panorama[0:3840, x_pos:x_pos+w] = img
        print(f"Placed Camera 01{i+1:02d} at X = {x_pos}")

    cv2.imwrite("panorama_clean.png", panorama)
    print(f"Clean panorama saved. Size: Width = {total_width}, Height = 3840")

if __name__ == "__main__":
    create_clean_panorama()

