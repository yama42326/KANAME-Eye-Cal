import numpy as np
import cv2
import random
import json

np.set_printoptions(suppress=True)


def compute_Pure_Translation_RANSAC(good_matches, kp_1, kp_2, y_tolerance=15.0):
    """カメラリグ用の純粋な平行移動（dx, dy）をRANSACで推定する"""
    if len(good_matches) == 0:
        return np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64), 0

    pts1 = np.float64([kp_1[m.queryIdx].pt for m in good_matches])
    pts2 = np.float64([kp_2[m.trainIdx].pt for m in good_matches])

    valid = np.abs(pts1[:, 1] - pts2[:, 1]) <= y_tolerance
    if np.sum(valid) >= 2:
        pts1 = pts1[valid]
        pts2 = pts2[valid]

    if len(pts1) == 0:
        return np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64), 0

    displacements = pts2 - pts1
    max_iters = 2000
    inlier_thr = 2.5
    best_dx, best_dy = np.mean(displacements[:, 0]), np.mean(displacements[:, 1])
    max_inliers = -1
    best_inlier_count = 0

    for _ in range(max_iters):
        idx = random.randint(0, len(displacements) - 1)
        dx, dy = displacements[idx]
        
        errors = np.linalg.norm(displacements - np.array([dx, dy]), axis=1)
        inliers = errors < inlier_thr
        count = int(np.sum(inliers))
        
        if count > max_inliers:
            max_inliers = count
            best_inlier_count = count
            if count > 0:
                best_dx = np.median(displacements[inliers, 0])
                best_dy = np.median(displacements[inliers, 1])
            else:
                best_dx, best_dy = dx, dy

    H = np.array([[1.0, 0.0, best_dx],
                  [0.0, 1.0, best_dy],
                  [0.0, 0.0, 1.0]], dtype=np.float64)
    return H, best_inlier_count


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


def filter_keypoints_by_region(kp, des, width, height, region_type, ratio=0.15, y_limit_ratio=0.8):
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
    scale_y = target_height / natural_h if natural_h > 0 else 1.0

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

    crop_y_min = int(max(y_mins)) if y_mins else 0
    crop_y_max = int(min(y_maxs)) if y_maxs else target_height

    return M_list, crop_y_min, crop_y_max


def task_03():
    image_paths = [
        r'/home/kaname/work/python/kaname20260827_1748/56.jpg',
        r'/home/kaname/work/python/kaname20260827_1748/57.jpg',
        r'/home/kaname/work/python/kaname20260827_1748/58.jpg',
        r'/home/kaname/work/python/kaname20260827_1748/59.jpg',
        r'/home/kaname/work/python/kaname20260827_1748/60.jpg',
        r'/home/kaname/work/python/kaname20260827_1748/61.jpg',
        r'/home/kaname/work/python/kaname20260827_1748/62.jpg',
        r'/home/kaname/work/python/kaname20260827_1748/63.jpg',
        r'/home/kaname/work/python/kaname20260827_1748/64.jpg',
        r'/home/kaname/work/python/kaname20260827_1748/65.jpg',
        r'/home/kaname/work/python/kaname20260827_1748/66.jpg',
        r'/home/kaname/work/python/kaname20260827_1748/67.jpg',
        r'/home/kaname/work/python/kaname20260827_1748/68.jpg',
        r'/home/kaname/work/python/kaname20260827_1748/69.jpg'
    ]
    images = [cv2.imread(p) for p in image_paths]
    for path, img in zip(image_paths, images):
        if img is None:
            raise FileNotFoundError(f"Failed to load image from {path}. Please check the file path.")

    num_imgs = len(images)
    sift = cv2.SIFT_create(contrastThreshold=0.005, nOctaveLayers=4)
    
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
        kp_r, des_r = filter_keypoints_by_region(kps_raw[i], dess_raw[i], widths[i], heights[i], 'right', ratio=0.15, y_limit_ratio=0.8)
        kp_r_list.append(kp_r)
        des_r_list.append(des_r)
        
        kp_l, des_l = filter_keypoints_by_region(kps_raw[i+1], dess_raw[i+1], widths[i+1], heights[i+1], 'left', ratio=0.15, y_limit_ratio=0.8)
        kp_l_list.append(kp_l)
        des_l_list.append(des_l)

    H_relative = []
    match_counts = []
    translations = []

    for i in range(num_imgs - 1):
        print(f"Processing pair {i} ({i+1:04d} right) - {i+1} ({i+2:04d} left)")
        good_matches = get_best_matches(des_r_list[i], des_l_list[i], thr=0.65)
        
        # Fallback with relaxed threshold if matches are critically low
        if len(good_matches) < 3:
            print(f"  -> Low matches ({len(good_matches)}), retrying with relaxed threshold...")
            good_matches = get_best_matches(des_r_list[i], des_l_list[i], thr=0.75)

        print(f"Number of good matches: {len(good_matches)}")
        match_counts.append(len(good_matches))

        H_rel, inlier_count = compute_Pure_Translation_RANSAC(good_matches, kp_r_list[i], kp_l_list[i], y_tolerance=15.0)
        H_relative.append(H_rel)
        translations.append((H_rel[0, 2], H_rel[1, 2]))

    # Handle zero/failed matches by interpolating valid neighbor translations
    valid_translations = [t for idx, t in enumerate(translations) if match_counts[idx] >= 3]
    fallback_dx = np.median([t[0] for t in valid_translations]) if valid_translations else -widths[0] * 0.8
    fallback_dy = np.median([t[1] for t in valid_translations]) if valid_translations else 0.0

    for i in range(num_imgs - 1):
        if match_counts[i] < 3:
            print(f"Warning: Pair {i} has insufficient matches ({match_counts[i]}). Using fallback translation: dx={fallback_dx:.2f}, dy={fallback_dy:.2f}")
            H_relative[i] = np.array([
                [1.0, 0.0, fallback_dx],
                [0.0, 1.0, fallback_dy],
                [0.0, 0.0, 1.0]
            ], dtype=np.float64)

    homographies = [np.eye(3, dtype=np.float64) for _ in range(num_imgs)]
    homographies[0] = np.eye(3, dtype=np.float64)

    current_inv_cumulative = np.eye(3, dtype=np.float64)
    for i in range(num_imgs - 1):
        current_inv_cumulative = current_inv_cumulative @ np.linalg.inv(H_relative[i])
        homographies[i+1] = current_inv_cumulative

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

