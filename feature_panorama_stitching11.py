import numpy as np
import cv2
import random

np.set_printoptions(suppress=True)


def compute_Pure_Translation_RANSAC(good_matches, kp_1, kp_2, y_tolerance=10.0):
    """カメラリグ用の純粋な平行移動（dx, dy）をRANSACで推定する"""
    if len(good_matches) == 0:
        return np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)

    pts1 = np.float64([kp_1[m.queryIdx].pt for m in good_matches])
    pts2 = np.float64([kp_2[m.trainIdx].pt for m in good_matches])

    # y座標の許容差フィルター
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


def stitch_multiple_images(images, homographies):
    assert len(images) == len(homographies)

    def corners(w, h):
        return np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float64)

    def warp_pts(pts, H):
        pts_h = np.hstack([pts, np.ones((pts.shape[0], 1), dtype=np.float64)])
        q = (H @ pts_h.T).T
        q = q[:, :2] / q[:, 2:3]
        return q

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

    T = np.array([[1.0, 0.0, shift_x], [0.0, 1.0, shift_y], [0.0, 0.0, 1.0]], dtype=np.float64)

    acc = np.zeros((out_h, out_w, 3), dtype=np.float64)
    wgt = np.zeros((out_h, out_w, 1), dtype=np.float64)
    for img, H in zip(images, homographies):
        W = cv2.warpPerspective(img, T @ H, (out_w, out_h))
        mask = (np.sum(W, axis=2, keepdims=True) > 0).astype(np.float64)
        acc += W.astype(np.float64) * mask
        wgt += mask

    result = (acc / np.maximum(wgt, 1.0)).astype(np.uint8)
    return result


def task_03():
    image_paths = [r'./data/0101_frame100.jpg', r'./data/0102_frame100.jpg', r'./data/0103_frame100.jpg']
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

    h0, w0 = images[0].shape[:2]
    h1, w1 = images[1].shape[:2]
    h2, w2 = images[2].shape[:2]

    kp_0101_r, des_0101_r = filter_keypoints_by_region(kps_raw[0], dess_raw[0], w0, h0, 'right', ratio=0.1, y_limit_ratio=2/3)
    kp_0102_l, des_0102_l = filter_keypoints_by_region(kps_raw[1], dess_raw[1], w1, h1, 'left', ratio=0.1, y_limit_ratio=2/3)

    kp_0102_r, des_0102_r = filter_keypoints_by_region(kps_raw[1], dess_raw[1], w1, h1, 'right', ratio=0.1, y_limit_ratio=2/3)
    kp_0103_l, des_0103_l = filter_keypoints_by_region(kps_raw[2], dess_raw[2], w2, h2, 'left', ratio=0.1, y_limit_ratio=2/3)

    pair_matches = {}

    print("Processing pair 0 (0101 right) - 1 (0102 left)")
    good_01 = get_best_matches(des_0101_r, des_0102_l, thr=0.6)
    pair_matches[(0, 1)] = good_01
    print(f"Number of good matches (0101 - 0102): {len(good_01)}")
    vis_01 = cv2.drawMatchesKnn(images[0], kp_0101_r, images[1], kp_0102_l, [[m] for m in good_01], None, flags=2)
    cv2.imwrite("matches_0101_0102.png", vis_01)

    print("Processing pair 1 (0102 right) - 2 (0103 left)")
    good_12 = get_best_matches(des_0102_r, des_0103_l, thr=0.6)
    pair_matches[(1, 2)] = good_12
    print(f"Number of good matches (0102 - 0103): {len(good_12)}")
    vis_12 = cv2.drawMatchesKnn(images[1], kp_0102_r, images[2], kp_0103_l, [[m] for m in good_12], None, flags=2)
    cv2.imwrite("matches_0102_0103.png", vis_12)

    homographies = [np.eye(3, dtype=np.float64) for _ in range(num_imgs)]
    homographies[0] = np.eye(3, dtype=np.float64)

    # 平行移動ベースの変換行列を計算
    H_0_to_1 = compute_Pure_Translation_RANSAC(pair_matches[(0, 1)], kp_0101_r, kp_0102_l, y_tolerance=10.0)
    homographies[1] = np.linalg.inv(H_0_to_1)

    H_1_to_2 = compute_Pure_Translation_RANSAC(pair_matches[(1, 2)], kp_0102_r, kp_0103_l, y_tolerance=10.0)
    homographies[2] = np.linalg.inv(H_0_to_1) @ np.linalg.inv(H_1_to_2)

    print("Creating final panorama...")
    final_panorama = stitch_multiple_images(images, homographies)
    cv2.imwrite("panorama.png", final_panorama)


if __name__ == "__main__":
    task_03()

