import numpy as np
import cv2

np.set_printoptions(suppress=True, precision=4)

def estimate_horizontal_shift(img1, img2, y_limit_ratio=2/3):
    """隣接カメラ間の純粋な水平方向の移動量 (dx) を高精度に推定"""
    h, w = img1.shape[:2]
    sift = cv2.SIFT_create(contrastThreshold=0.01)
    
    gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)
    
    kp1, des1 = sift.detectAndCompute(gray1, None)
    kp2, des2 = sift.detectAndCompute(gray2, None)
    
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
        return 0.0

    des1_f = np.array(des1_f, dtype=des1.dtype)
    des2_f = np.array(des2_f, dtype=des2.dtype)
    
    bf = cv2.BFMatcher(cv2.NORM_L2)
    
    # 修正: match_pair ごとに長さ（2つ入っているか）を確認する
    knn12 = bf.knnMatch(des1_f, des2_f, k=2)
    good12 = {}
    for match_pair in knn12:
        if len(match_pair) >= 2:
            m, n = match_pair
            if m.distance < 0.6 * n.distance:
                good12[m.queryIdx] = m
                
    knn21 = bf.knnMatch(des2_f, des1_f, k=2)
    good21 = {}
    for match_pair in knn21:
        if len(match_pair) >= 2:
            m, n = match_pair
            if m.distance < 0.6 * n.distance:
                good21[m.queryIdx] = m
    
    good_matches = [m for qidx, m in good12.items() if m.trainIdx in good21 and good21[m.trainIdx].trainIdx == qidx]
    
    if len(good_matches) < 2:
        return 0.0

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

    dx_list = [0.0]
    for i in range(num_imgs - 1):
        print(f"Calculating shift between Camera 01{i+1:02d} and 01{i+2:02d}...")
        dx = estimate_horizontal_shift(images[i], images[i+1])
        dx_list.append(dx)

    cumulative_x = [0.0]
    for i in range(num_imgs - 1):
        step = w + dx_list[i+1]
        cumulative_x.append(cumulative_x[-1] + step)

    min_x = min(cumulative_x)
    x_offsets = [x - min_x for x in cumulative_x]
    total_width = int(max([x + w for x in x_offsets]))

    print(f"\n--- 14 Pure-Translation Homography Matrices (Canvas Size: {total_width}x{h}) ---")

    final_homographies = []
    warped_images = []

    for idx, img in enumerate(images):
        tx = x_offsets[idx]
        H_pure_translation = np.array([
            [1.0, 0.0, tx],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0]
        ], dtype=np.float64)
        
        final_homographies.append(H_pure_translation)
        
        print(f"\nCamera 01{idx+1:02d} Matrix (tx = {tx:.2f}):")
        print(H_pure_translation)

        warped = cv2.warpPerspective(img, H_pure_translation, (total_width, h))
        warped_images.append(warped)
        cv2.imwrite(f"warped_01{idx+1:02d}.png", warped)

    final_panorama = np.zeros((h, total_width, 3), dtype=np.uint8)
    for warped in warped_images:
        mask = (np.sum(warped, axis=2, keepdims=True) > 0).astype(np.float64)
        final_panorama = final_panorama + (warped.astype(np.float64) * mask).astype(np.uint8)
    
    cv2.imwrite("panorama_clean.png", final_panorama)
    print("\nAll 14 homography matrices generated and individual frames warped successfully.")

if __name__ == "__main__":
    generate_pure_translation_homographies()

