import numpy as np
import cv2
import random

np.set_printoptions(suppress=True, precision=4)


def compute_Pure_Translation_RANSAC(good_matches, kp_1, kp_2, y_tolerance=10.0):
    if len(good_matches) == 0:
        return np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)

    pts1 = np.float64([kp_1[m.queryIdx].pt for m in good_matches])
    pts2 = np.float64([kp_2[m.trainIdx].pt for m in good_matches])

    valid = np.abs(pts1[:, 1] - pts2[:, 1]) <= y_tolerance
    if np.sum(valid) >= 2:
        pts1 = pts1[valid]
        pts2 = pts2[valid]

    if len(pts1) == 0:
        return np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)

    displacements = pts2 - pts1
    max_iters = 2000
    inlier_thr = 2.0
    best_dx, best_dy = np.mean(displacements[:, 0]), np.mean(displacements[:, 1])
    max_inliers = -1

    for _ in range(max_iters):
        idx = random.randint(0, len(displacements) - 1)
        dx, dy = displacements[idx]
        
        errors = np.linalg.norm(displacements - np.array([dx, dy]), axis=1)
        inliers = errors < inlier_thr
        count = int(np.sum(inliers))
        
        if count > max_inliers:
            max_inliers = count
            if np.sum(inliers) > 0:
                best_dx = np.median(displacements[inliers, 0])
                best_dy = np.median(displacements[inliers, 1])
            else:
                best_dx, best_dy = dx, dy

    H = np.array([[1.0, 0.0, best_dx],
                  [0.0, 1.0, best_dy],
                  [0.0, 0.0, 1.0]], dtype=np.float64)
    return H


def get_best_matches(des_1, des_2, thr=0.6):
    if des_1 is None or des_2 is None or len(des_1) == 0 or len(des_2) == 0:
        return []

    bf = cv2.BFMatcher(cv2.NORM_L2)
    knn12 = bf.knnMatch(des_1, des_2, k=2)
    good12 = {}
    for match_pair in knn12:
        if len(match_pair) < 2:
            continue
        m, n = match_pair
        if (m.distance * m.distance) < (thr * thr) * (n.distance * n.distance):
            good12[m.queryIdx] = m

    knn21 = bf.knnMatch(des_2, des_1, k=2)
    good21 = {}
    for match_pair in knn21:
        if len(match_pair) < 2:
            continue
        m, n = match_pair
        if (m.distance * m.distance) < (thr * thr) * (n.distance * n.distance):
            good21[m.queryIdx] = m

    good_matches = []
    for qidx, m in good12.items():
        tidx = m.trainIdx
        if tidx in good21 and good21[tidx].trainIdx == qidx:
            good_matches.append(m)

    good_matches.sort(key=lambda mm: mm.distance)
    return good_matches


def filter_keypoints_by_region(kp, des, width, height, region_type, ratio=0.1, y_limit_ratio=2/3):
    margin_x = width * ratio
    max_y = height * y_limit_ratio
    
    filtered_kp = []
    filtered_des = []
    for i, p in enumerate(kp):
        x, y = p.pt
        if y > max_y:
            continue
            
        if region_type == 'left' and x <= margin_x:
            filtered_kp.append(p)
            filtered_des.append(des[i])
        elif region_type == 'right' and x >= (width - margin_x):
            filtered_kp.append(p)
            filtered_des.append(des[i])
    
    if len(filtered_des) > 0:
        filtered_des = np.array(filtered_des, dtype=des.dtype)
    else:
        filtered_des = None
    return filtered_kp, filtered_des


def task_03():
    # 14台分（必要に応じてファイルパスを 0101〜0114 に拡張してください）
    image_paths = [
        r'./data/0101_frame100.jpg',
        r'./data/0102_frame100.jpg',
        r'./data/0103_frame100.jpg',
        r'./data/0104_frame100.jpg',
        r'./data/0105_frame100.jpg'
        # ... 0106 から 0114 まで追加可能
    ]
    
    images = [cv2.imread(p) for p in image_paths]
    for path, img in zip(image_paths, images):
        if img is None:
            raise FileNotFoundError(f"Failed to load image from {path}. Please check the file path.")

    num_imgs = len(images)
    sift = cv2.SIFT_create(contrastThreshold=0.01)
    
    kps_raw = []
    dess_raw = []
    for img in images:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        kp, des = sift.detectAndCompute(gray, None)
        kps_raw.append(kp)
        dess_raw.append(des)

    heights = [img.shape[0] for img in images]
    widths = [img.shape[1] for img in images]

    kp_r_list, des_r_list = [], []
    kp_l_list, des_l_list = [], []

    for i in range(num_imgs - 1):
        kp_r, des_r = filter_keypoints_by_region(kps_raw[i], dess_raw[i], widths[i], heights[i], 'right', ratio=0.1, y_limit_ratio=2/3)
        kp_r_list.append(kp_r)
        des_r_list.append(des_r)
        
        kp_l, des_l = filter_keypoints_by_region(kps_raw[i+1], dess_raw[i+1], widths[i+1], heights[i+1], 'left', ratio=0.1, y_limit_ratio=2/3)
        kp_l_list.append(kp_l)
        des_l_list.append(des_l)

    H_relative = []
    for i in range(num_imgs - 1):
        print(f"Processing pair {i} (Camera {i+1} right) - (Camera {i+2} left)")
        good_matches = get_best_matches(des_r_list[i], des_l_list[i], thr=0.6)
        print(f"Number of good matches: {len(good_matches)}")

        H_rel = compute_Pure_Translation_RANSAC(good_matches, kp_r_list[i], kp_l_list[i], y_tolerance=10.0)
        H_relative.append(H_rel)

    # 1. 各カメラの共通キャンバス（基準カメラ0101を基準とした絶対座標系）における全体サイズを計算
    def corners(w, h):
        return np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float64)

    def warp_pts(pts, H):
        pts_h = np.hstack([pts, np.ones((pts.shape[0], 1), dtype=np.float64)])
        q = (H @ pts_h.T).T
        q = q[:, :2] / q[:, 2:3]
        return q

    homographies = [np.eye(3, dtype=np.float64) for _ in range(num_imgs)]
    homographies[0] = np.eye(3, dtype=np.float64)
    current_inv_cumulative = np.eye(3, dtype=np.float64)
    for i in range(num_imgs - 1):
        current_inv_cumulative = current_inv_cumulative @ np.linalg.inv(H_relative[i])
        homographies[i+1] = current_inv_cumulative

    all_warped = []
    for img, H in zip(images, homographies):
        c = corners(img.shape[1], img.shape[0])
        all_warped.append(warp_pts(c, H))
    all_pts = np.vstack(all_warped)
    min_xy = np.floor(all_pts.min(axis=0)).astype(int)
    max_xy = np.ceil(all_pts.max(axis=0)).astype(int)

    shift_x = -min_xy[0] if min_xy[0] < 0 else 0
    shift_y = -min_xy[1] if min_xy[1] < 0 else 0
    out_w = int(max_xy[0] + shift_x)
    out_h = int(max_xy[1] + shift_y)

    # 全体キャンバスへのシフトを含めた最終変換行列（T @ H）を各カメラごとに生成・出力
    T = np.array([[1.0, 0.0, shift_x], [0.0, 1.0, shift_y], [0.0, 0.0, 1.0]], dtype=np.float64)

    print("\n--- Final 3x3 Homography Matrices (for individual camera warp) ---")
    final_transform_matrices = []
    for idx, H in enumerate(homographies):
        # 各カメラ映像を独立に共通パノラマ座標系へ配置するための行列
        H_final = T @ H
        final_transform_matrices.append(H_final)
        
        print(f"\nCamera 010{idx+1} Matrix:")
        print(H_final)
        
        # 2. 個別独立変換の実行例（必要に応じて個別の画像として保存・処理可能）
        warped_single = cv2.warpPerspective(images[idx], H_final, (out_w, out_h))
        cv2.imwrite(f"warped_010{idx+1}.png", warped_single)

    print(f"\nAll individual warped images saved. Canvas Size: Width = {out_w}, Height = {out_h}")


if __name__ == "__main__":
    task_03()

