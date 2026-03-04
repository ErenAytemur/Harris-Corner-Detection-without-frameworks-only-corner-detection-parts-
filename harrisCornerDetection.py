import os
import cv2
import math

# making a 2D list (matris)
def zeros2d(h, w, val=0.0):
    return [[val for _ in range(w)] for __ in range(h)]

# Correcting border overflows with edge padding.
def get_px(img, y, x):
    H = len(img)
    W = len(img[0])
    if y < 0:
        y = 0
    elif y >= H:
        y = H - 1
    if x < 0:
        x = 0
    elif x >= W:
        x = W - 1
    return img[y][x]

# 2D convolution
def conv2d_py(img, kernel):
    H, W = len(img), len(img[0])
    kh, kw = len(kernel), len(kernel[0])
    py, px = kh // 2, kw // 2

    # kernel flip for convolution
    kflip = [[kernel[kh - 1 - i][kw - 1 - j] for j in range(kw)] for i in range(kh)]

    out = zeros2d(H, W, 0.0)
    for y in range(H):
        for x in range(W):
            s = 0.0
            for i in range(kh):
                for j in range(kw):
                    yy = y + i - py
                    xx = x + j - px
                    s += get_px(img, yy, xx) * kflip[i][j]
            out[y][x] = s
    return out

# box filter (equal weighted average) (instead of Gaussian)
def box_filter_py(img, win):
    H, W = len(img), len(img[0])
    r = win // 2
    out = zeros2d(H, W, 0.0)
    area = float(win * win)

    for y in range(H):
        for x in range(W):
            s = 0.0
            for dy in range(-r, r + 1):
                for dx in range(-r, r + 1):
                    s += get_px(img, y + dy, x + dx)
            out[y][x] = s / area
    return out

# Harris
def harris_from_scratch_pure(gray_u8_list, k=0.04, win=3):
    SOBEL_X = [[-1, 0, 1],
               [-2, 0, 2],
               [-1, 0, 1]]
    SOBEL_Y = [[-1, -2, -1],
               [ 0,  0,  0],
               [ 1,  2,  1]]

    Ix = conv2d_py(gray_u8_list, SOBEL_X)  # gradients
    Iy = conv2d_py(gray_u8_list, SOBEL_Y)

    H, W = len(gray_u8_list), len(gray_u8_list[0])

    Ixx = zeros2d(H, W, 0.0)
    Iyy = zeros2d(H, W, 0.0)
    Ixy = zeros2d(H, W, 0.0)

    for y in range(H):
        row_ix = Ix[y]
        row_iy = Iy[y]
        for x in range(W):
            ix = row_ix[x]
            iy = row_iy[x]
            Ixx[y][x] = ix * ix
            Iyy[y][x] = iy * iy
            Ixy[y][x] = ix * iy

    Sxx = box_filter_py(Ixx, win)
    Syy = box_filter_py(Iyy, win)
    Sxy = box_filter_py(Ixy, win)

    R = zeros2d(H, W, 0.0)
    for y in range(H):
        for x in range(W):
            sxx = Sxx[y][x]
            syy = Syy[y][x]
            sxy = Sxy[y][x]
            det = sxx * syy - sxy * sxy
            trace = sxx + syy
            R[y][x] = det - k * (trace * trace)  # k= degree of punishing edges

    return R

# normalize 0..1
def normalize_0_1_py(R):
    H, W = len(R), len(R[0])
    rmin = R[0][0]
    rmax = R[0][0]
    for y in range(H):
        for x in range(W):
            v = R[y][x]
            if v < rmin:
                rmin = v
            if v > rmax:
                rmax = v

    out = zeros2d(H, W, 0.0)
    if rmax == rmin:
        return out

    scale = 1.0 / (rmax - rmin)
    for y in range(H):
        for x in range(W):
            out[y][x] = (R[y][x] - rmin) * scale
    return out

# top_k choosing (ordered list + binary search)
def topk_indices_py_noheap(Rp, top_k):
    H, W = len(Rp), len(Rp[0])
    best = []

    def insert_sorted(best_list, item):  #best always stay sorted with binary search 
        v = item[0]
        lo, hi = 0, len(best_list)
        while lo < hi:
            mid = (lo + hi) // 2
            if best_list[mid][0] < v:
                lo = mid + 1
            else:
                hi = mid
        best_list.insert(lo, item)

    for y in range(H):
        row = Rp[y]
        for x in range(W):
            v = row[x]
            if v <= 0:
                continue

            if len(best) < top_k:
                insert_sorted(best, (v, y, x))
            else:
                if v > best[0][0]:
                    best.pop(0)
                    insert_sorted(best, (v, y, x))

    return {(y, x) for (v, y, x) in best}

# Top-K + NMS (just one point should selected for each corner)
def extract_corners_topk_pure_noheap(R_norm_0_1, top_k=3000, nms_win=7):
    H, W = len(R_norm_0_1), len(R_norm_0_1[0])

    cand = topk_indices_py_noheap(R_norm_0_1, top_k)
    if not cand:
        return []

    r = nms_win // 2
    eps = 1e-12
    pts = []

    for (y, x) in cand:
        v = R_norm_0_1[y][x]
        if v <= 0:
            continue

        ok = True
        for dy in range(-r, r + 1):
            yy = y + dy
            if yy < 0:
                yy = 0
            elif yy >= H:
                yy = H - 1

            for dx in range(-r, r + 1):
                xx = x + dx
                if xx < 0:
                    xx = 0
                elif xx >= W:
                    xx = W - 1

                # only candidates are compared (for performance)
                if (yy, xx) in cand:
                    if R_norm_0_1[yy][xx] > v + eps:
                        ok = False
                        break
            if not ok:
                break

        if ok:
            pts.append((y, x))

    return pts

# point matching (minimal errors are ignored)
def match_points_pure(ptsA, ptsB, max_dist=1.0):
    if not ptsA or not ptsB:
        return 0, 0.0, 0.0

    used = [False] * len(ptsB)
    matched = 0

    for (ya, xa) in ptsA:
        best_j = -1
        best_d = 1e18

        # search in only not used b points
        for j, (yb, xb) in enumerate(ptsB):
            if used[j]:
                continue

            dx = xb - xa
            dy = yb - ya
            d = math.sqrt(dx * dx + dy * dy)

            if d < best_d:
                best_d = d
                best_j = j

        # closest but not used b points
        if best_j >= 0 and best_d <= max_dist:
            used[best_j] = True
            matched += 1

    precision = matched / float(len(ptsA)) if ptsA else 0.0
    recall = matched / float(len(ptsB)) if ptsB else 0.0
    return matched, precision, recall

def draw_points_cv(img_bgr, pts, color):
    out = img_bgr.copy()
    for (y, x) in pts:
        cv2.circle(out, (x, y), 3, color, 1, cv2.LINE_AA)
    return out


def main(img_path):
    print("[DEBUG] started", flush=True)

    img = cv2.imread(img_path)
    if img is None:
        raise FileNotFoundError(f"Image unreadable: {img_path}")

    # gray conversion 
    H, W = img.shape[0], img.shape[1]
    gray = zeros2d(H, W, 0)  

    for y in range(H):
        row_gray = gray[y]
        for x in range(W):
            b = int(img[y, x, 0])
            g = int(img[y, x, 1])
            r = int(img[y, x, 2])
            v = int(0.114 * b + 0.587 * g + 0.299 * r)
            if v < 0:
                v = 0
            elif v > 255:
                v = 255
            row_gray[x] = v

    # setting the resize values
    max_w = 800
    if W > max_w:
        s = max_w / float(W)
        new_w = int(W * s)
        new_h = int(H * s)
        if new_w < 1:
            new_w = 1
        if new_h < 1:
            new_h = 1

        # resize gray (nearest neighbor)
        gray_res = zeros2d(new_h, new_w, 0)
        for y2 in range(new_h):
            y0 = int(y2 * H / float(new_h))
            if y0 >= H:
                y0 = H - 1
            row_out = gray_res[y2]
            row_in = gray[y0]
            for x2 in range(new_w):
                x0 = int(x2 * W / float(new_w))
                if x0 >= W:
                    x0 = W - 1
                row_out[x2] = row_in[x0]

        # resize color img (nearest neighbor) for drawing/saving
        img_res = [[[0, 0, 0] for _ in range(new_w)] for __ in range(new_h)]
        for y2 in range(new_h):
            y0 = int(y2 * H / float(new_h))
            if y0 >= H:
                y0 = H - 1
            for x2 in range(new_w):
                x0 = int(x2 * W / float(new_w))
                if x0 >= W:
                    x0 = W - 1
                # keep BGR order
                img_res[y2][x2][0] = int(img[y0, x0, 0])
                img_res[y2][x2][1] = int(img[y0, x0, 1])
                img_res[y2][x2][2] = int(img[y0, x0, 2])

        # img2: create cv2 image from resized list
        img2 = cv2.imread(img_path)
        img2 = img2[0:new_h, 0:new_w].copy()
        for y2 in range(new_h):
            for x2 in range(new_w):
                img2[y2, x2, 0] = img_res[y2][x2][0]
                img2[y2, x2, 1] = img_res[y2][x2][1]
                img2[y2, x2, 2] = img_res[y2][x2][2]

        img = img2
        gray = gray_res
        H, W = new_h, new_w
        print(f"[DEBUG] resized (manual) -> (H={H}, W={W})", flush=True)
    else:
        print(f"[DEBUG] size -> (H={H}, W={W})", flush=True)

    # OpenCV reference
    gray_cv = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    if gray_cv is None:
        gray_cv = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    gray_cv = gray_cv[0:H, 0:W].copy()
    for y in range(H):
        for x in range(W):
            gray_cv[y, x] = gray[y][x]

    print("[DEBUG] OpenCV cornerHarris", flush=True)
    R_cv = cv2.cornerHarris(gray_cv.astype("float32"), blockSize=3, ksize=3, k=0.04)
    R_cv_n = cv2.normalize(
        R_cv,
        None,
        alpha=0,
        beta=1,
        norm_type=cv2.NORM_MINMAX,
        dtype=cv2.CV_32F
    )

    # Scratch
    print("[DEBUG] Scratch Harris", flush=True)
    R_sc_list = harris_from_scratch_pure(gray, k=0.04, win=3)
    R_sc_n = normalize_0_1_py(R_sc_list)

    # Corner extraction
    corners = cv2.goodFeaturesToTrack(
        gray_cv,
        maxCorners=3000,
        qualityLevel=0.05,
        minDistance=7,
        blockSize=3,
        useHarrisDetector=True,
        k=0.04
    )

    pts_cv = []
    if corners is not None:
        for c in corners:
            x, y = c[0]
            pts_cv.append((int(y), int(x)))

    pts_sc = extract_corners_topk_pure_noheap(R_sc_n, top_k=3000, nms_win=7)

    print(f"[DEBUG] pts_cv={len(pts_cv)} pts_sc={len(pts_sc)}", flush=True)

    matched, prec, rec = match_points_pure(pts_sc, pts_cv, max_dist=1.0)
    print("=== Results ===", flush=True)
    print(f"Matched:   {matched}", flush=True)
    print(f"Precision: {prec:.3f}", flush=True)
    print(f"Recall:    {rec:.3f}", flush=True)

    # save
    vis_cv = draw_points_cv(img, pts_cv, (0, 0, 255))
    vis_sc = draw_points_cv(img, pts_sc, (0, 255, 0))

    out_dir = os.path.dirname(os.path.abspath(__file__))
    cv2.imwrite(os.path.join(out_dir, "opencv_harris.png"), vis_cv)
    cv2.imwrite(os.path.join(out_dir, "scratch_harris.png"), vis_sc)

    print("[DEBUG] Saved: opencv_harris.png, scratch_harris.png", flush=True)


if __name__ == "__main__":
    main(r"C:\Users\erena\OneDrive\Desktop\bilgisayarlı görmenin temelleri\ornek.png")
