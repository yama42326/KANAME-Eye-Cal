import numpy as np
import cv2

np.set_printoptions(suppress=True, precision=4)

def estimate_horizontal_shift(img1, img2, y_limit_ratio=2/3):
    h, w = img1.shape[:2]
    sift = cv2.SIFT_create(contrastThreshold=0.01)
    
    gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)
    
    kp1, des1 = sift.detectAndCompute(gray1, None)
    kp2, des2 = sift.detectAndCompute(gray2, None)
    
    margin_x = w * 0.15  # 探索マージンを少し拡大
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
        return None  # 失敗時はNoneを返す

    des1_f = np.array(des1_f, dtype=des1.dtype)
    des2_f = np.array(des2_f, dtype=des2.dtype)
    
    bf = cv2.BFMatcher(cv2.NORM_L2)
    knn12 = bf.knnMatch(des1_f, des2_f, k=2)
    good12 = {}
    for match_pair in knn12:
        if len(match_pair) >= 2:
            m, n = match_pair
            if m.distance < 0.7 * n.distance:  # 閾値を少し緩和してマッチングしやすくする
                good12[m.queryIdx] = m
                
    knn21 = bf.knnMatch(des2_f, des1_f, k=2)
    good21 = {}
    for match_pair in knn21:
        if len(match_pair) >= 2:
            m, n = match_pair
            if m.distance < 0.7 * n.distance:
                good21[m.queryIdx] = m
    
    good_matches = [m for qidx, m in good12.items() if m.trainIdx in good21 and good21[m.trainIdx].trainIdx == qidx]
    
    if len(good_matches) < 2:
        return None

    pts1 = np.float64([idx1[m.queryIdx].pt for m in good_matches])
    pts2 = np.float64([idx2[m.trainIdx].pt for m in good_matches])
    
    displacements = pts2 - pts1
    return float(np.median(displacements))

def generate_pure_translation_homographies():
    image_paths = [f'./data/01{i:02d}_frame100.jpg' for i in range(1, 15)]
    
    images = []
    for p in image_paths:
        img = cv2.imread(p)
        if img is None:
            raise FileNotFoundError(f"Image not found: {p}")
        if img.shape[0] != 3840 or img.shape[1] != 2160:
            img = cv2.resize(img, (2160, 3840))
        images.append(img)

    num_imgs = len(images)
    h, w = 3840, 2160

    # 想定されるデフォルトの重なり幅（例: カメラ幅の 80% 配置 = 20% オーバーラップ）
    default_step = int(w * 0.8)

    dx_list = [0.0]
    for i in range(num_imgs - 1):
        print(f"Calculating shift between Camera 01{i+1:02d} and 01{i+2:02d}...")
        dx = estimate_horizontal_shift(images[i], images[i+1])
        if dx is None:
            print(f"  -> Matching failed. Using default step ({default_step} px).")
            # マッチング失敗時はデフォルトのピッチ幅を採用
            step = default_step
        else:
            step = w + dx
        dx_list.append(step)

    cumulative_x = [0.0]
    for i in range(num_imgs - 1):
        cumulative_x.append(cumulative_x[-1] + dx_list[i+1])

    min_x = min(cumulative_x)
    x_offsets = [int(x - min_x) for x in cumulative_x]
    total_width = max([x + w for x in x_offsets])

    print(f"\n--- Canvas Size: {total_width}x{h} ---")

    warped_images = []
    for idx, img in enumerate(images):
        tx = x_offsets[idx]
        H_pure_translation = np.array([
            [1.0, 0.0, tx],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0]
        ], dtype=np.float64)
        
        warped = cv2.warpPerspective(img, H_pure_translation, (total_width, h))
        warped_images.append(warped)

    # 重み付き平均（ブレンディング）による綺麗な結合処理
    acc = np.zeros((h, total_width, 3), dtype=np.float64)
    wgt = np.zeros((h, total_width, 1), dtype=np.float64)

    for warped in warped_images:
        mask = (np.sum(warped, axis=2, keepdims=True) > 0).astype(np.float64)
        acc += warped.astype(np.float64) * mask
        wgt += mask

    final_panorama = (acc / np.maximum(wgt, 1.0)).astype(np.uint8)
    
    cv2.imwrite("panorama_clean.png", final_panorama)
    print("Clean panorama generated successfully.")

if __name__ == "__main__":
    generate_pure_translation_homographies()

