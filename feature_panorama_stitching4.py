import numpy as np
import cv2
import random

np.set_printoptions(suppress=True)


# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -

def compute_Horizontal_Homography_RANSAC(good_matches, kp_1, kp_2, image_1, image_2, y_tolerance=10.0):
    """水平方向の並びを前提としたカスタムRANSAC（y座標の許容差フィルター付き）。"""
    filtered_matches = []
    for m in good_matches:
        pt1 = kp_1[m.queryIdx].pt
        pt2 = kp_2[m.trainIdx].pt
        if abs(pt1[1] - pt2[1]) <= y_tolerance:
            filtered_matches.append(m)

    if len(filtered_matches) < 2:
        filtered_matches = good_matches

    if len(filtered_matches) < 2:
        raise ValueError("Need at least 2 matches for horizontal alignment")

    def dlt_homography(p1, p2):
        n = p1.shape[0]
        A = []
        for i in range(n):
            x, y = p1[i]
            u, v = p2[i]
            A.append([-x, -y, -1, 0, 0, 0, u * x, u * y, u])
            A.append([0, 0, 0, -x, -y, -1, v * x, v * y, v])
        A = np.asarray(A, dtype=np.float64)
        _, _, Vt = np.linalg.svd(A)
        H = Vt[-1].reshape(3, 3)
        if abs(H[2, 2]) > 1e-12:
            H = H / H[2, 2]
        return H

    def project(pts, H):
        pts_h = np.hstack([pts, np.ones((pts.shape[0], 1), dtype=np.float64)])
        q = (H @ pts_h.T).T
        q = q[:, :2] / q[:, 2:3]
        return q

    pts1 = np.float64([kp_1[m.queryIdx].pt for m in filtered_matches])
    pts2 = np.float64([kp_2[m.trainIdx].pt for m in filtered_matches])

    if len(filtered_matches) < 4:
        dx = np.mean(pts2[:, 0] - pts1[:, 0])
        dy = np.mean(pts2[:, 1] - pts1[:, 1])
        H = np.array([[1.0, 0.0, dx],
                      [0.0, 1.0, dy],
                      [0.0, 0.0, 1.0]], dtype=np.float64)
        return H

    max_iters = 2000
    inlier_thr = 3.0
    best_inliers = None
    best_H = None
    best_count = -1

    idx_all = list(range(len(filtered_matches)))
    for _ in range(max_iters):
        sample = random.sample(idx_all, 4)
        H = dlt_homography(pts1[sample], pts2[sample])
        pred = project(pts1, H)
        err = np.linalg.norm(pred - pts2, axis=1)
        inliers = err < inlier_thr
        cnt = int(np.sum(inliers))
        if cnt > best_count:
            best_count = cnt
            best_inliers = inliers
            best_H = H
            if best_count > 0.85 * len(filtered_matches):
                break

    if best_inliers is None or best_count < 2:
        dx = np.mean(pts2[:, 0] - pts1[:, 0])
        dy = np.mean(pts2[:, 1] - pts1[:, 1])
        return np.array([[1.0, 0.0, dx], [0.0, 1.0, dy], [0.0, 0.0, 1.0]], dtype=np.float64)

    best_H = dlt_homography(pts1[best_inliers], pts2[best_inliers])
    return best_H


def get_best_matches(des_1, des_2, thr=0.4):
    """Symmetric best-match ratio test with mutual consistency."""
    if des_1 is None or des_2 is None:
        return []

    bf = cv2.BFMatcher(cv2.NORM_L2)

    knn12 = bf.knnMatch(des_1, des_2, k=2)
    good12 = {}
    for m, n in knn12:
        if (m.distance * m.distance) < (thr * thr) * (n.distance * n.distance):
            good12[m.queryIdx] = m

    knn21 = bf.knnMatch(des_2, des_1, k=2)
    good21 = {}
    for m, n in knn21:
        if (m.distance * m.distance) < (thr * thr) * (n.distance * n.distance):
            good21[m.queryIdx] = m

    good_matches = []
    for qidx, m in good12.items():
        tidx = m.trainIdx
        if tidx in good21 and good21[tidx].trainIdx == qidx:
            good_matches.append(m)

    good_matches.sort(key=lambda mm: mm.distance)
    return good_matches


def stitch_multiple_images(images, homographies):
    """Stitch multiple images into a panorama."""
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
    # Load adjacent camera images in order: 0101 (left), 0102 (center), 0103 (right)
    image_paths = [r'./data/0101_frame100.jpg', r'./data/0102_frame100.jpg', r'./data/0103_frame100.jpg']
    images = [cv2.imread(p) for p in image_paths]
    for path, img in zip(image_paths, images):
        if img is None:
            raise FileNotFoundError(f"Failed to load image from {path}. Please check the file path.")

    num_imgs = len(images)
    sift = cv2.SIFT_create()
    kps = []
    dess = []
    for img in images:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        kp, des = sift.detectAndCompute(gray, None)
        kps.append(kp)
        dess.append(des)

    # 隣接ペア (0101-0102 と 0102-0103) のみマッチングを取得する
    pair_matches = {}

    print("Processing pair 0 (0101) - 1 (0102)")
    good_01 = get_best_matches(dess[0], dess[1], thr=0.4)
    pair_matches[(0, 1)] = good_01
    vis_01 = cv2.drawMatchesKnn(images[0], kps[0], images[1], kps[1], [[m] for m in good_01], None, flags=2)
    cv2.imwrite("matches_0101_0102.png", vis_01)

    print("Processing pair 1 (0102) - 2 (0103)")
    good_12 = get_best_matches(dess[1], dess[2], thr=0.4)
    pair_matches[(1, 2)] = good_12
    vis_12 = cv2.drawMatchesKnn(images[1], kps[1], images[2], kps[2], [[m] for m in good_12], None, flags=2)
    cv2.imwrite("matches_0102_0103.png", vis_12)

    # 中央の 0102 (index 1) を基準 (Reference) とする
    ref_idx = 1
    print(f"Selected reference image index: {ref_idx} (0102_frame100.jpg)")

    homographies = [np.eye(3, dtype=np.float64) for _ in range(num_imgs)]

    # 1. 0101 (index 0) から 0102 (index 1) へのホモグラフィを計算
    H_0_to_1 = compute_Horizontal_Homography_RANSAC(
        pair_matches[(0, 1)], kps[0], kps[1], images[0], images[1], y_tolerance=10.0
    )
    homographies[0] = H_0_to_1

    # 2. 0102 (index 1) から 0103 (index 2) へのホモグラフィを計算し、逆行列をとって 0103 -> 0102 に変換する
    H_1_to_2 = compute_Horizontal_Homography_RANSAC(
        pair_matches[(1, 2)], kps[1], kps[2], images[1], images[2], y_tolerance=10.0
    )
    homographies[2] = np.linalg.inv(H_1_to_2)

    # 基準画像自身 (index 1) は単位行列のまま
    homographies[1] = np.eye(3, dtype=np.float64)

    print("Creating final panorama...")
    final_panorama = stitch_multiple_images(images, homographies)
    cv2.imwrite("panorama.png", final_panorama)


if __name__ == "__main__":
    task_03()

