import json

import cv2
import numpy as np

np.set_printoptions(suppress=True)

# ------------------------------------------------------------------
# 設定
# ------------------------------------------------------------------
IMAGE_PATHS = [
    r'/home/kaname/work/python/kaname20261008_0831/56.jpg',
    r'/home/kaname/work/python/kaname20261008_0831/57.jpg',
    r'/home/kaname/work/python/kaname20261008_0831/58.jpg',
    # r'/home/kaname/work/python/kaname20261008_0831/59.jpg',
]

REGION_RATIO = 0.4        # 左右端の何割から特徴点を拾うか(回転があるので広めに)
Y_LIMIT_RATIO = 1.0       # 画像の上から何割までを使うか(1.0で全域)
MATCH_THR = 0.7           # Ratio Test閾値
REPROJ_THR = 3.0          # findHomographyの再投影誤差しきい値[px]
MIN_INLIERS = 8           # これ未満なら失敗として停止
PER_CAMERA_WIDTH = 2160   # 1台あたりの目安幅(出力の最大幅 = これ x 台数)
TARGET_H = 3840           # 出力の最大高さ
SAVE_MATCH_VIS = True     # インライア対応の可視化画像を保存するか

# 特徴点で推定できないペア用の手動指定。キーはペア番号(0: 1枚目->2枚目, 1: 2枚目->3枚目)、
# 値は「画像i -> 画像i+1」の3x3行列。例(右隣は左へdx=-1500px、dy=0だけずれて見える場合):
#   1: np.array([[1, 0, -1500], [0, 1, 0], [0, 0, 1]], dtype=np.float64),
MANUAL_H_REL = {}


# ------------------------------------------------------------------
# 特徴点マッチング
# ------------------------------------------------------------------
def get_best_matches(des_1, des_2, thr=0.55):
    """Ratio Test + 相互一致チェック"""
    if des_1 is None or des_2 is None or len(des_1) < 2 or len(des_2) < 2:
        return []

    bf = cv2.BFMatcher(cv2.NORM_L2)

    def one_way(a, b):
        good = {}
        for pair in bf.knnMatch(a, b, k=2):
            if len(pair) < 2:
                continue
            m, n = pair
            if m.distance < thr * n.distance:
                good[m.queryIdx] = m
        return good

    good12 = one_way(des_1, des_2)
    good21 = one_way(des_2, des_1)

    good_matches = []
    for qidx, m in good12.items():
        tidx = m.trainIdx
        if tidx in good21 and good21[tidx].trainIdx == qidx:
            good_matches.append(m)

    good_matches.sort(key=lambda mm: mm.distance)
    return good_matches


def filter_keypoints_by_region(kp, des, width, height, region_type, ratio=0.1, y_limit_ratio=1.0):
    """左端 or 右端の帯にあるキーポイントだけを残す"""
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


# ------------------------------------------------------------------
# ホモグラフィ推定
# ------------------------------------------------------------------
def compute_Homography_RANSAC(good_matches, kp_1, kp_2, reproj_thr=3.0, min_inliers=8):
    """画像1 -> 画像2 のホモグラフィを推定する。
    失敗時は例外を投げる(黙って単位行列を返さない)。
    戻り値: (H, インライアのマッチ一覧)
    """
    if len(good_matches) < 4:
        raise RuntimeError(f"マッチ数が不足しています ({len(good_matches)} < 4)")

    pts1 = np.float32([kp_1[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
    pts2 = np.float32([kp_2[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)

    method = cv2.USAC_MAGSAC if hasattr(cv2, "USAC_MAGSAC") else cv2.RANSAC
    H, mask = cv2.findHomography(pts1, pts2, method, reproj_thr)

    if H is None or mask is None:
        raise RuntimeError("findHomography が解を返しませんでした")

    inlier_matches = [m for m, k in zip(good_matches, mask.ravel()) if k]
    n_inliers = len(inlier_matches)
    print(f"  inliers: {n_inliers}/{len(good_matches)}")
    if n_inliers < min_inliers:
        raise RuntimeError(f"インライアが少なすぎます ({n_inliers} < {min_inliers})")

    H = H.astype(np.float64)
    H /= H[2, 2]
    return H, inlier_matches


# ------------------------------------------------------------------
# 出力座標系の計算
# ------------------------------------------------------------------
def compute_independent_matrices(images, homographies, max_width, max_height):
    """全画像が収まるキャンバスを計算し、各画像 -> キャンバスの行列を返す。
    X/Yは同じ倍率(一様スケール)にして、画像が引き伸ばされないようにする。
    """
    def corners(w, h):
        return np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float64)

    def warp_pts(pts, H):
        pts_h = np.hstack([pts, np.ones((pts.shape[0], 1), dtype=np.float64)])
        q = (H @ pts_h.T).T
        return q[:, :2] / q[:, 2:3]

    all_pts = np.vstack([warp_pts(corners(img.shape[1], img.shape[0]), H)
                         for img, H in zip(images, homographies)])
    min_xy = all_pts.min(axis=0)
    max_xy = all_pts.max(axis=0)

    natural_w = max_xy[0] - min_xy[0]
    natural_h = max_xy[1] - min_xy[1]
    if natural_w <= 0 or natural_h <= 0:
        raise RuntimeError("キャンバスサイズが不正です。ホモグラフィが破綻している可能性があります")

    s = min(max_width / natural_w, max_height / natural_h)
    out_w = max(1, int(round(natural_w * s)))
    out_h = max(1, int(round(natural_h * s)))

    T_shift = np.array([[1.0, 0.0, -min_xy[0]],
                        [0.0, 1.0, -min_xy[1]],
                        [0.0, 0.0, 1.0]], dtype=np.float64)
    T_scale = np.array([[s, 0.0, 0.0],
                        [0.0, s, 0.0],
                        [0.0, 0.0, 1.0]], dtype=np.float64)

    M_list = [T_scale @ T_shift @ H for H in homographies]

    # 全カメラが共通して写っているY範囲
    y_mins, y_maxs = [], []
    for img, M_i in zip(images, M_list):
        W = cv2.warpPerspective(img, M_i, (out_w, out_h))
        coords = np.argwhere(np.sum(W, axis=2) > 0)
        if len(coords) > 0:
            y_mins.append(coords[:, 0].min())
            y_maxs.append(coords[:, 0].max())

    crop_y_min = int(max(y_mins)) if y_mins else 0
    crop_y_max = int(min(y_maxs)) if y_maxs else out_h
    if crop_y_min >= crop_y_max:
        print("警告: 共通のY範囲がありません。クロップを全高に戻します")
        crop_y_min, crop_y_max = 0, out_h

    return M_list, crop_y_min, crop_y_max, out_w, out_h


# ------------------------------------------------------------------
# メイン処理
# ------------------------------------------------------------------
def task_03():
    image_paths = IMAGE_PATHS
    images = [cv2.imread(p) for p in image_paths]
    for path, img in zip(image_paths, images):
        if img is None:
            raise FileNotFoundError(f"Failed to load image from {path}. Please check the file path.")

    num_imgs = len(images)
    if num_imgs < 2:
        raise ValueError("2枚以上の画像が必要です")

    sift = cv2.SIFT_create(contrastThreshold=0.01)

    kps_raw, dess_raw = [], []
    for img in images:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        kp, des = sift.detectAndCompute(gray, None)
        kps_raw.append(kp)
        dess_raw.append(des)

    heights = [img.shape[0] for img in images]
    widths = [img.shape[1] for img in images]

    kp_r_list, des_r_list, kp_l_list, des_l_list = [], [], [], []
    for i in range(num_imgs - 1):
        kp_r, des_r = filter_keypoints_by_region(
            kps_raw[i], dess_raw[i], widths[i], heights[i], 'right',
            ratio=REGION_RATIO, y_limit_ratio=Y_LIMIT_RATIO)
        kp_r_list.append(kp_r)
        des_r_list.append(des_r)

        kp_l, des_l = filter_keypoints_by_region(
            kps_raw[i + 1], dess_raw[i + 1], widths[i + 1], heights[i + 1], 'left',
            ratio=REGION_RATIO, y_limit_ratio=Y_LIMIT_RATIO)
        kp_l_list.append(kp_l)
        des_l_list.append(des_l)

    # 隣接ペアごとのホモグラフィ(画像i -> 画像i+1)
    H_relative = []
    for i in range(num_imgs - 1):
        print(f"Processing pair {i} ({i + 1:04d} right) - {i + 1} ({i + 2:04d} left)")
        if i in MANUAL_H_REL:
            print("  manual homography is used")
            H_relative.append(np.asarray(MANUAL_H_REL[i], dtype=np.float64))
            continue
        print(f"  keypoints: right={len(kp_r_list[i])}, left={len(kp_l_list[i])}")
        good_matches = get_best_matches(des_r_list[i], des_l_list[i], thr=MATCH_THR)
        print(f"  Number of good matches: {len(good_matches)}")

        try:
            H_rel, inliers = compute_Homography_RANSAC(
                good_matches, kp_r_list[i], kp_l_list[i],
                reproj_thr=REPROJ_THR, min_inliers=MIN_INLIERS)
        except RuntimeError as e:
            raise RuntimeError(f"pair {i} ({image_paths[i]} - {image_paths[i + 1]}): {e}") from e

        print(f"  H_rel =\n{H_rel}")
        H_relative.append(H_rel)

        if SAVE_MATCH_VIS:
            vis = cv2.drawMatches(images[i], kp_r_list[i], images[i + 1], kp_l_list[i],
                                  inliers, None,
                                  flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
            scale = 1600.0 / vis.shape[1]
            vis = cv2.resize(vis, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            vis_name = f"matches_{i + 1}_{i + 2}.jpg"
            cv2.imwrite(vis_name, vis)
            print(f"  Saved {vis_name}")

    # 画像0を基準にした各画像の変換(画像k -> 画像0)
    homographies = [np.eye(3, dtype=np.float64) for _ in range(num_imgs)]
    cumulative = np.eye(3, dtype=np.float64)
    for i in range(num_imgs - 1):
        cumulative = cumulative @ np.linalg.inv(H_relative[i])
        cumulative /= cumulative[2, 2]
        homographies[i + 1] = cumulative

    target_w_max = PER_CAMERA_WIDTH * num_imgs
    M_list, crop_y_min, crop_y_max, target_w, target_h = compute_independent_matrices(
        images, homographies, max_width=target_w_max, max_height=TARGET_H)

    print(f"Canvas: {target_w} x {target_h}")
    print(f"Computed Crop Y Range: y_min = {crop_y_min}, y_max = {crop_y_max}")

    # 各画素で「画像の中心に近い」カメラを採用する
    max_weights = np.zeros((target_h, target_w), dtype=np.float64)
    best_indices = np.full((target_h, target_w), -1, dtype=np.int32)
    warped_full_list = []

    for idx, (img, M_i) in enumerate(zip(images, M_list)):
        warped_full = cv2.warpPerspective(img, M_i, (target_w, target_h))
        warped_full_list.append(warped_full)

        base_mask = (np.sum(warped_full, axis=2) > 0).astype(np.uint8) * 255
        if np.sum(base_mask) > 0:
            dist = cv2.distanceTransform(base_mask, cv2.DIST_L2, 3)
            cv2.normalize(dist, dist, 0, 1.0, cv2.NORM_MINMAX)
            wgt_img = dist
        else:
            wgt_img = np.zeros((target_h, target_w), dtype=np.float64)

        update_mask = wgt_img > max_weights
        max_weights[update_mask] = wgt_img[update_mask]
        best_indices[update_mask] = idx

    # 各カメラの基本クロップ範囲(キャンバス座標でのX最小・最大)
    base_crop_ranges = []
    for warped_full in warped_full_list:
        coords = np.argwhere(np.sum(warped_full[crop_y_min:crop_y_max, :, :], axis=2) > 0)
        if len(coords) > 0:
            x_min = int(coords[:, 1].min())
            x_max = int(coords[:, 1].max()) + 1
        else:
            x_min, x_max = 0, target_w
        base_crop_ranges.append((x_min, x_max))

    config_data = {
        "target_width": target_w,
        "target_height": target_h,
        "crop_y_min": crop_y_min,
        "crop_y_max": crop_y_max,
        "cameras": []
    }

    for idx, (img, M_i) in enumerate(zip(images, M_list)):
        base_x_min, base_x_max = base_crop_ranges[idx]

        # 隣接カメラとの重なりを半分ずつ解消するようにクロップ位置を内側へ詰める
        target_x_min = base_x_min
        target_x_max = base_x_max

        if idx > 0:
            prev_base_x_max = base_crop_ranges[idx - 1][1]
            overlap_left = max(0, prev_base_x_max - target_x_min)
            target_x_min += int(overlap_left / 2)

        if idx < num_imgs - 1:
            next_base_x_min = base_crop_ranges[idx + 1][0]
            overlap_right = max(0, target_x_max - next_base_x_min)
            target_x_max -= int(overlap_right / 2)

        if target_x_min >= target_x_max:
            target_x_min = base_x_min
            target_x_max = base_x_max

        # ローカル変換行列(元画像 -> そのカメラ専用の出力画像)
        T_offset = np.array([
            [1.0, 0.0, -float(base_x_min)],
            [0.0, 1.0, -float(crop_y_min)],
            [0.0, 0.0, 1.0]
        ], dtype=np.float64)

        M_local = T_offset @ M_i
        output_w = int(base_x_max - base_x_min)
        output_h = int(crop_y_max - crop_y_min)

        local_crop_x_min = int(target_x_min - base_x_min)
        local_crop_x_max = int(target_x_max - base_x_min)

        warped_cropped = cv2.warpPerspective(img, M_local, (output_w, output_h))

        filename = f"camera_{idx + 1}_warped.jpg"
        cv2.imwrite(filename, warped_cropped)
        print(f"Saved {filename} (Shape: {warped_cropped.shape}) | "
              f"Auto-Trimmed X: {local_crop_x_min} ~ {local_crop_x_max}")

        config_data["cameras"].append({
            "camera_id": idx + 1,
            "local_homography_matrix": M_local.tolist(),
            "output_width": output_w,
            "output_height": output_h,
            "crop_x_min": local_crop_x_min,
            "crop_x_max": local_crop_x_max
        })

    final_panorama = np.zeros((target_h, target_w, 3), dtype=np.uint8)
    for i in range(num_imgs):
        mask_i = (best_indices == i)
        if np.any(mask_i):
            final_panorama[mask_i] = warped_full_list[i][mask_i]

    masked_panorama = np.zeros_like(final_panorama)
    masked_panorama[crop_y_min:crop_y_max, :, :] = final_panorama[crop_y_min:crop_y_max, :, :]

    cv2.imwrite("panorama.png", masked_panorama)
    print("Saved panorama.png successfully.")

    with open("camera_transform_config.json", "w", encoding="utf-8") as f:
        json.dump(config_data, f, indent=4, ensure_ascii=False)

    print("Saved camera_transform_config.json successfully.")


if __name__ == "__main__":
    task_03()
