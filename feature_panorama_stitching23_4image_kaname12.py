import numpy as np
import cv2
import random
import json

np.set_printoptions(suppress=True)


def compute_Pure_Translation_RANSAC(good_matches, kp_1, kp_2, y_tolerance=10.0):
    """カメラリグ用の純粋な平行移動（dx, dy）をRANSACで推定する"""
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


def get_best_matches(des_1, des_2, thr=0.65):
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


def filter_keypoints_by_region(kp, des, width, height, region_type, ratio=0.15, y_limit_ratio=1.0):
    margin_x = width * ratio
    max_y = height * y_limit_ratio
    
    filtered_kp = []
    filtered_des = []
    if des is not None:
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


def compute_independent_matrices(images, homographies, target_width=2160 * 14, target_height=3840):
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
    min_xy = all_pts.min(axis=0)
    max_xy = all_pts.max(axis=0)

    natural_w = max_xy[0] - min_xy[0]
    natural_h = max_xy[1] - min_xy[1]

    scale_x = target_width / natural_w if natural_w > 0 else 1.0
    scale_y = 1.0  # 1:1を維持して高さ3840を固定

    shift_x = -min_xy[0]
    shift_y = -min_xy[1]

    T_shift = np.array([[1.0, 0.0, shift_x], [0.0, 1.0, shift_y], [0.0, 0.0, 1.0]], dtype=np.float64)
    T_scale = np.array([[scale_x, 0.0, 0.0], [0.0, scale_y, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)

    M_list = []
    for H in homographies:
        M_i = T_scale @ T_shift @ H
        M_list.append(M_i)

    y_mins = []
    y_maxs = []
    for img, M_i in zip(images, homographies):
        W = cv2.warpPerspective(img, T_scale @ T_shift @ M_i, (target_width, target_height))
        coords = np.argwhere(np.sum(W, axis=2) > 0)
        if len(coords) > 0:
            y_mins.append(coords[:, 0].min())
            y_maxs.append(coords[:, 0].max())

    crop_y_min = int(min(y_mins)) if y_mins else 0
    crop_y_max = int(max(y_maxs)) if y_maxs else target_height

    return M_list, crop_y_min, crop_y_max


def task_03():
    image_paths = [
        r'/home/kaname/work/python/kaname20260914_1515_AIISPon/56.jpg',
        r'/home/kaname/work/python/kaname20260914_1515_AIISPon/57.jpg',
        r'/home/kaname/work/python/kaname20260914_1515_AIISPon/58.jpg',
        r'/home/kaname/work/python/kaname20260914_1515_AIISPon/59.jpg',
        r'/home/kaname/work/python/kaname20260914_1515_AIISPon/60.jpg',
        r'/home/kaname/work/python/kaname20260914_1515_AIISPon/61.jpg',
        r'/home/kaname/work/python/kaname20260914_1515_AIISPon/62.jpg',
        r'/home/kaname/work/python/kaname20260914_1515_AIISPon/63.jpg',
        r'/home/kaname/work/python/kaname20260914_1515_AIISPon/64.jpg',
        r'/home/kaname/work/python/kaname20260914_1515_AIISPon/65.jpg',
        r'/home/kaname/work/python/kaname20260914_1515_AIISPon/66.jpg',
        r'/home/kaname/work/python/kaname20260914_1515_AIISPon/67.jpg',
        r'/home/kaname/work/python/kaname20260914_1515_AIISPon/68.jpg',
        r'/home/kaname/work/python/kaname20260914_1515_AIISPon/69.jpg'
    ]
    images = [cv2.imread(p) for p in image_paths]
    for path, img in zip(image_paths, images):
        if img is None:
            raise FileNotFoundError(f"Failed to load image from {path}. Please check the file path.")

    num_imgs = len(images)
    sift = cv2.SIFT_create(contrastThreshold=0.005)
    
    kps_raw = []
    dess_raw = []
    for img in images:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        kp, des = sift.detectAndCompute(gray, None)
        kps_raw.append(kp)
        dess_raw.append(des)

    heights = [img.shape[0] for img in images]
    widths = [img.shape[1] for img in images]

    kp_r_list = []
    des_r_list = []
    kp_l_list = []
    des_l_list = []

    for i in range(num_imgs - 1):
        kp_r, des_r = filter_keypoints_by_region(kps_raw[i], dess_raw[i], widths[i], heights[i], 'right', ratio=0.15, y_limit_ratio=1.0)
        kp_r_list.append(kp_r)
        des_r_list.append(des_r)
        
        kp_l, des_l = filter_keypoints_by_region(kps_raw[i+1], dess_raw[i+1], widths[i+1], height_limit := heights[i+1], 'left', ratio=0.15, y_limit_ratio=1.0)
        kp_l_list.append(kp_l)
        des_l_list.append(des_l)

    # =========================================================================
    # 修正ポイント：107と108のペア（インデックス6: 62.jpg右端 と 63.jpg左端）をアンカーとして最優先処理
    # =========================================================================
    anchor_pair_idx = 6  # 62.jpg(7番目, idx6) と 63.jpg(8番目, idx7) の間のペア
    print(f"=== [Priority Step] Processing anchor pair {anchor_pair_idx} (Cameras 107-108 equivalent) first ===")
    
    good_matches_anchor = get_best_matches(des_r_list[anchor_pair_idx], des_l_list[anchor_pair_idx], thr=0.65)
    print(f"Anchor pair good matches: {len(good_matches_anchor)}")
    
    H_anchor = compute_Pure_Translation_RANSAC(good_matches_anchor, kp_r_list[anchor_pair_idx], kp_l_list[anchor_pair_idx], y_tolerance=10.0)
    
    dx_anchor = H_anchor[0, 2]
    if len(good_matches_anchor) < 5 or abs(dx_anchor) < 1e-5:
        dx_anchor = widths[0] * 0.9
        H_anchor = np.array([[1.0, 0.0, dx_anchor], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    print(f"Anchor Rig Step dx: {dx_anchor}")

    # 相対ホモグラフィ配列の初期化
    H_relative = [np.eye(3, dtype=np.float64) for _ in range(num_imgs - 1)]
    H_relative[anchor_pair_idx] = H_anchor

    # 全ペアの相対ホモグラフィを算出（アンカー以外も個別に計算しておく）
    valid_dxs = [dx_anchor]

    for i in range(num_imgs - 1):
        if i == anchor_pair_idx:
            continue
        print(f"Processing pair {i}")
        good_matches = get_best_matches(des_r_list[i], des_l_list[i], thr=0.65)
        H_rel = compute_Pure_Translation_RANSAC(good_matches, kp_r_list[i], kp_l_list[i], y_tolerance=10.0)
        
        dx = H_rel[0, 2]
        if len(good_matches) >= 5 and abs(dx) > 1e-5:
            valid_dxs.append(dx)
            H_relative[i] = H_rel
        else:
            # マッチングが弱い箇所はアンカーのステップ幅でフォールバック
            print(f"Weak matches for pair {i}, falling back to anchor rig step: {dx_anchor}")
            H_relative[i] = np.array([[1.0, 0.0, dx_anchor], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)

    # =========================================================================
    # アンカー（カメラindex: anchor_pair_idx + 1 を基準＝単位行列とする）から左右に累積展開
    # =========================================================================
    homographies = [np.eye(3, dtype=np.float64) for _ in range(num_imgs)]
    
    # 基準となるカメラ（カメラ 108 相当、index = anchor_pair_idx + 1）を原点(I)とする
    ref_camera_idx = anchor_pair_idx + 1
    homographies[ref_camera_idx] = np.eye(3, dtype=np.float64)

    # 1. 右側へ累積（ref_camera_idx から右方向へ）
    curr_H_right = np.eye(3, dtype=np.float64)
    for i in range(ref_camera_idx, num_imgs - 1):
        # i から i+1 への変換を適用していく
        curr_H_right = curr_H_right @ H_relative[i]
        homographies[i + 1] = curr_H_right

    # 2. 左側へ累積（ref_camera_idx から左方向へ逆向きに累積）
    curr_H_left = np.eye(3, dtype=np.float64)
    for i in range(ref_camera_idx - 1, -1, -1):
        # i+1 から i への逆変換を適用していく
        curr_H_left = curr_H_left @ np.linalg.inv(H_relative[i])
        homographies[i] = curr_H_left

    target_w = 2160 * 14
    target_h = 3840
    M_list, crop_y_min, crop_y_max = compute_independent_matrices(images, homographies, target_width=target_w, target_height=target_h)

    print(f"Computed Crop Y Range: y_min = {crop_y_min}, y_max = {crop_y_max}")

    acc = np.zeros((target_h, target_w, 3), dtype=np.float64)
    wgt = np.zeros((target_h, target_w, 1), dtype=np.float64)

    config_data = {
        "target_width": target_w,
        "target_height": target_h,
        "crop_y_min": crop_y_min,
        "crop_y_max": crop_y_max,
        "cameras": []
    }

    for idx, (img, M_i) in enumerate(zip(images, M_list)):
        warped_full = cv2.warpPerspective(img, M_i, (target_w, target_h))
        
        coords = np.argwhere(np.sum(warped_full[crop_y_min:crop_y_max, :, :], axis=2) > 0)
        if len(coords) > 0:
            x_min = coords[:, 1].min()
            x_max = coords[:, 1].max() + 1
        else:
            x_min, x_max = 0, target_w

        T_offset = np.array([
            [1.0, 0.0, -float(x_min)],
            [0.0, 1.0, -float(crop_y_min)],
            [0.0, 0.0,  1.0]
        ], dtype=np.float64)
        
        M_local = T_offset @ M_i
        output_w = int(x_max - x_min)
        output_h = int(crop_y_max - crop_y_min)

        warped_cropped = cv2.warpPerspective(img, M_local, (output_w, output_h))

        filename = f"camera_{idx+1}_warped.jpg"
        cv2.imwrite(filename, warped_cropped)
        print(f"Saved {filename} (Shape: {warped_cropped.shape})")

        config_data["cameras"].append({
            "camera_id": idx + 1,
            "local_homography_matrix": M_local.tolist(),
            "output_width": output_w,
            "output_height": output_h
        })

        mask = (np.sum(warped_full, axis=2, keepdims=True) > 0).astype(np.float64)
        acc += warped_full.astype(np.float64) * mask
        wgt += mask

    final_panorama = (acc / np.maximum(wgt, 1.0)).astype(np.uint8)
    
    masked_panorama = np.zeros_like(final_panorama)
    masked_panorama[crop_y_min:crop_y_max, :, :] = final_panorama[crop_y_min:crop_y_max, :, :]

    cv2.imwrite("panorama.png", masked_panorama)
    print("Saved panorama.png successfully.")

    with open("camera_transform_config.json", "w", encoding="utf-8") as f:
        json.dump(config_data, f, indent=4, ensure_ascii=False)
    
    print("Saved camera_transform_config.json successfully.")


if __name__ == "__main__":
    task_03()
