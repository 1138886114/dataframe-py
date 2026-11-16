# cython: language_level=3
# cython: boundscheck=False
# cython: wraparound=False
# cython: cdivision=True

import numpy as np
from libc.math cimport tan, floor, exp

ctypedef fused img_t:
    unsigned char
    unsigned int
    int


def rgb_to_gray(unsigned char[:, :, :] img, bint is_bgr=False):
    """可选：RGB/BGR 转 uint8 灰度图（替代 cv2.cvtColor）"""
    cdef int H = img.shape[0]
    cdef int W = img.shape[1]
    out_np = np.empty((H, W), dtype=np.uint8)
    cdef unsigned char[:, :] out = out_np
    cdef int y, x
    cdef double v

    with nogil:
        for y in range(H):
            for x in range(W):
                if is_bgr:
                    v = 0.114 * img[y, x, 0] + 0.587 * img[y, x, 1] + 0.299 * img[y, x, 2]
                else:
                    v = 0.299 * img[y, x, 0] + 0.587 * img[y, x, 1] + 0.114 * img[y, x, 2]
                if v > 255.0:
                    v = 255.0
                out[y, x] = <unsigned char>floor(v + 0.5)
    return out_np


cdef void _gaussian_blur_3x3(
    img_t[:, :] src,
    unsigned char[:, :] dst,
    double[:, :] tmp,
    int H,
    int W
) nogil:
    cdef double k0 = 0.23899426
    cdef double k1 = 0.52201148
    cdef double k2 = 0.23899426
    cdef int y, x, xl, xr, yu, yd
    cdef double val

    for y in range(H):
        for x in range(W):
            xl = x - 1 if x > 0 else 0
            xr = x + 1 if x + 1 < W else W - 1
            tmp[y, x] = k0 * src[y, xl] + k1 * src[y, x] + k2 * src[y, xr]

    for y in range(H):
        yu = y - 1 if y > 0 else 0
        yd = y + 1 if y + 1 < H else H - 1
        for x in range(W):
            val = k0 * tmp[yu, x] + k1 * tmp[y, x] + k2 * tmp[yd, x]
            if val < 0.0:
                val = 0.0
            elif val > 255.0:
                val = 255.0
            dst[y, x] = <unsigned char>floor(val + 0.5)


cdef void _adaptive_threshold_inv(
    unsigned char[:, :] gray,
    unsigned char[:, :] binary_out,
    unsigned char[:, :] inv_buf,
    double[:, :] tmp_buf,
    double[:] kern,
    int block_size,
    int C_param,
    int H,
    int W
) nogil:
    cdef int half = block_size // 2
    cdef double sigma = 0.3 * ((block_size - 1) * 0.5 - 1.0) + 0.8
    cdef double s = 0.0
    cdef int i, y, x, xx, yy, th
    cdef double acc

    for i in range(block_size):
        acc = <double>(i - half)
        kern[i] = exp(-(acc * acc) / (2.0 * sigma * sigma))
        s += kern[i]
    for i in range(block_size):
        kern[i] /= s

    for y in range(H):
        for x in range(W):
            inv_buf[y, x] = 255 - gray[y, x]

    for y in range(H):
        for x in range(W):
            acc = 0.0
            for i in range(block_size):
                xx = x + i - half
                if xx < 0:
                    xx = 0
                elif xx >= W:
                    xx = W - 1
                acc += kern[i] * inv_buf[y, xx]
            tmp_buf[y, x] = acc

    for y in range(H):
        for x in range(W):
            acc = 0.0
            for i in range(block_size):
                yy = y + i - half
                if yy < 0:
                    yy = 0
                elif yy >= H:
                    yy = H - 1
                acc += kern[i] * tmp_buf[yy, x]
            th = <int>floor(acc + 0.5) - C_param
            binary_out[y, x] = 255 if inv_buf[y, x] > th else 0


cdef void _morph_open_line(
    unsigned char[:, :] img,
    unsigned char[:, :] out,
    unsigned char[:, :] eroded_buf,
    int[:] dy,
    int[:] dx,
    int k_len,
    int H,
    int W,
    int tol_y,
    int tol_x
) nogil:
    cdef int y, x, k, yy, xx, ty, tx, keep, matched

    for y in range(H):
        for x in range(W):
            keep = 1
            for k in range(k_len):
                yy = y + dy[k]
                xx = x + dx[k]
                if yy < 0 or yy >= H or xx < 0 or xx >= W:
                    keep = 0
                    break
                if img[yy, xx] == 0:
                    matched = 0
                    if tol_y > 0:
                        for ty in range(1, tol_y + 1):
                            if yy - ty >= 0 and img[yy - ty, xx] > 0:
                                matched = 1
                                break
                            if yy + ty < H and img[yy + ty, xx] > 0:
                                matched = 1
                                break
                    elif tol_x > 0:
                        for tx in range(1, tol_x + 1):
                            if xx - tx >= 0 and img[yy, xx - tx] > 0:
                                matched = 1
                                break
                            if xx + tx < W and img[yy, xx + tx] > 0:
                                matched = 1
                                break
                    if matched == 0:
                        keep = 0
                        break
            eroded_buf[y, x] = keep

    for y in range(H):
        for x in range(W):
            if eroded_buf[y, x] != 0:
                for k in range(k_len):
                    yy = y + dy[k]
                    xx = x + dx[k]
                    if 0 <= yy < H and 0 <= xx < W:
                        out[yy, xx] = 255


cdef void _run_angle(
    unsigned char[:, :] bin_img,
    unsigned char[:, :] out_h,
    unsigned char[:, :] out_v,
    unsigned char[:, :] eroded_buf,
    int[:] h_dy, int[:] h_dx, int h_half, int h_klen,
    int[:] v_dy, int[:] v_dx, int v_half, int v_klen,
    int H, int W,
    double angle_deg,
    int tolerance
) nogil:
    cdef double deg2rad = 3.141592653589793 / 180.0
    cdef double tan_a = tan(angle_deg * deg2rad)
    cdef int idx, d

    h_dx[0] = 0
    h_dy[0] = 0
    idx = 1
    for d in range(1, h_half + 1):
        h_dx[idx] = d
        h_dy[idx] = <int>floor(d * tan_a + 0.5)
        idx += 1
        h_dx[idx] = -d
        h_dy[idx] = <int>floor(-d * tan_a + 0.5)
        idx += 1
    _morph_open_line(bin_img, out_h, eroded_buf, h_dy, h_dx, h_klen, H, W, tolerance, 0)

    v_dy[0] = 0
    v_dx[0] = 0
    idx = 1
    for d in range(1, v_half + 1):
        v_dy[idx] = d
        v_dx[idx] = <int>floor(d * tan_a + 0.5)
        idx += 1
        v_dy[idx] = -d
        v_dx[idx] = <int>floor(-d * tan_a + 0.5)
        idx += 1
    _morph_open_line(bin_img, out_v, eroded_buf, v_dy, v_dx, v_klen, H, W, 0, tolerance)


cdef int _filter_components(
    unsigned char[:, :] mask,
    unsigned char[:, :] out_h,
    unsigned char[:, :] out_v,
    int[:, :] labels,
    int[:] queue,
    int H,
    int W,
    int min_header_w,
    int min_header_h
) nogil:
    """
    8-连通域拓扑过滤：
    保留“存在横竖线交叉的网格（表格）”或“超长独立线条（页眉/页脚）”
    彻底消除大号文字残留的孤立笔画，同时返回有效连通域总数 n_kept
    """
    cdef int dy8[8]
    cdef int dx8[8]
    dy8[0] = -1; dx8[0] = -1
    dy8[1] = -1; dx8[1] =  0
    dy8[2] = -1; dx8[2] =  1
    dy8[3] =  0; dx8[3] = -1
    dy8[4] =  0; dx8[4] =  1
    dy8[5] =  1; dx8[5] = -1
    dy8[6] =  1; dx8[6] =  0
    dy8[7] =  1; dx8[7] =  1

    cdef int y, x, head, tail, pos, cy, cx, ny, nx, d, i
    cdef int min_y, max_y, min_x, max_x, bbox_w, bbox_h
    cdef int intersections, has_h, has_v, keep
    cdef int kept_id = 0
    cdef int tmp_id = -1

    for y in range(H):
        for x in range(W):
            if mask[y, x] > 0 and labels[y, x] == 0:
                labels[y, x] = tmp_id
                head = 0
                tail = 0
                queue[tail] = y * W + x
                tail += 1

                min_y = y; max_y = y
                min_x = x; max_x = x
                intersections = 0
                has_h = 0
                has_v = 0

                while head < tail:
                    pos = queue[head]
                    head += 1
                    cy = pos // W
                    cx = pos % W

                    if cy < min_y: min_y = cy
                    if cy > max_y: max_y = cy
                    if cx < min_x: min_x = cx
                    if cx > max_x: max_x = cx

                    if out_h[cy, cx] > 0:
                        has_h = 1
                    if out_v[cy, cx] > 0:
                        has_v = 1
                    if out_h[cy, cx] > 0 and out_v[cy, cx] > 0:
                        intersections += 1

                    for d in range(8):
                        ny = cy + dy8[d]
                        nx = cx + dx8[d]
                        if 0 <= ny < H and 0 <= nx < W:
                            if mask[ny, nx] > 0 and labels[ny, nx] == 0:
                                labels[ny, nx] = tmp_id
                                queue[tail] = ny * W + nx
                                tail += 1

                bbox_w = max_x - min_x + 1
                bbox_h = max_y - min_y + 1

                # 判定是否为有效表格或页眉/页脚横线
                keep = 0
                if has_h and has_v and intersections >= 1:
                    keep = 1
                elif bbox_w >= min_header_w or bbox_h >= min_header_h:
                    keep = 1

                if keep:
                    kept_id += 1
                    for i in range(tail):
                        pos = queue[i]
                        labels[pos // W, pos % W] = kept_id
                else:
                    for i in range(tail):
                        pos = queue[i]
                        cy = pos // W
                        cx = pos % W
                        labels[cy, cx] = 0
                        mask[cy, cx] = 0

    return kept_id


cdef double _eval_grouped_projection_energy(
    int[:] h_ys, int[:] h_xs, int[:] h_offsets,
    int[:] v_ys, int[:] v_xs, int[:] v_offsets,
    int n_kept,
    int[:] hist, int hist_len, int offset,
    int H, int W,
    double angle_deg
) nogil:
    """
    分连通域独立计算投影直方图能量并累加，彻底杜绝并排/堆叠多表跨表伪对齐
    """
    cdef double deg2rad = 3.141592653589793 / 180.0
    cdef double tan_a = tan(angle_deg * deg2rad)
    cdef int cid, i, b, start, end
    cdef int h_span = H + 2 * offset + 2
    cdef int v_span = W + 2 * offset + 2
    cdef double energy = 0.0
    cdef double c

    if h_span > hist_len:
        h_span = hist_len
    if v_span > hist_len:
        v_span = hist_len

    for cid in range(1, n_kept + 1):
        # 该表格/横线自身的横线投影
        start = h_offsets[cid]
        end = h_offsets[cid + 1]
        if end > start:
            for i in range(h_span):
                hist[i] = 0
            for i in range(start, end):
                b = offset + <int>floor(h_ys[i] - h_xs[i] * tan_a + 0.5)
                if 0 <= b < h_span:
                    hist[b] += 1
            for i in range(h_span):
                if hist[i] > 0:
                    c = <double>hist[i]
                    energy += c * c

        # 该表格自身的竖线投影
        start = v_offsets[cid]
        end = v_offsets[cid + 1]
        if end > start:
            for i in range(v_span):
                hist[i] = 0
            for i in range(start, end):
                b = offset + <int>floor(v_xs[i] + v_ys[i] * tan_a + 0.5)
                if 0 <= b < v_span:
                    hist[b] += 1
            for i in range(v_span):
                if hist[i] > 0:
                    c = <double>hist[i]
                    energy += c * c

    return energy


def extract_table_mask_and_angle(
    img_t[:, :] gray_img,
    double max_angle=10.0,
    double coarse_step=2.0,
    int tolerance=1,
    int block_size=15,
    int C_param=-2
):
    """
    适配多表堆叠、并排窄表、页眉页脚与文本干扰的全自动表格提取（无 OpenCV）

    返回:
        (mask, angle):
            mask  -> np.ndarray(uint8), 过滤文字与噪点后的完整表格+页眉页脚掩膜
            angle -> float, 图像顺时针偏转角度（度）
    """
    cdef int H = gray_img.shape[0]
    cdef int W = gray_img.shape[1]
    mask_np = np.zeros((H, W), dtype=np.uint8)
    if H == 0 or W == 0:
        return mask_np, 0.0

    if block_size % 2 == 0:
        block_size += 1

    # 1. 非对称自适应线长（兼顾 3~5 行矮表竖线与并排窄表横线）
    cdef int min_hw = H if H < W else W
    cdef int h_len = W // 28
    cdef int v_len = min_hw // 35
    if h_len < 25: h_len = 25
    if h_len > 80: h_len = 80
    if v_len < 20: v_len = 20
    if v_len > 45: v_len = 45
    if h_len > W: h_len = W
    if v_len > H: v_len = H

    cdef int h_half = h_len // 2
    cdef int v_half = v_len // 2
    cdef int h_klen = 2 * h_half + 1
    cdef int v_klen = 2 * v_half + 1

    # 分配内存视图缓冲
    blurred_np = np.empty((H, W), dtype=np.uint8)
    inv_np = np.empty((H, W), dtype=np.uint8)
    bin_np = np.empty((H, W), dtype=np.uint8)
    tmp_f_np = np.empty((H, W), dtype=np.float64)
    kern_np = np.empty(block_size, dtype=np.float64)

    out_h_np = np.zeros((H, W), dtype=np.uint8)
    out_v_np = np.zeros((H, W), dtype=np.uint8)
    eroded_np = np.empty((H, W), dtype=np.uint8)

    cdef unsigned char[:, :] blurred = blurred_np
    cdef unsigned char[:, :] inv_buf = inv_np
    cdef unsigned char[:, :] bin_img = bin_np
    cdef double[:, :] tmp_buf = tmp_f_np
    cdef double[:] kern = kern_np

    cdef unsigned char[:, :] out_h = out_h_np
    cdef unsigned char[:, :] out_v = out_v_np
    cdef unsigned char[:, :] eroded_buf = eroded_np
    cdef unsigned char[:, :] mask = mask_np

    h_dy_np = np.empty(h_klen, dtype=np.int32)
    h_dx_np = np.empty(h_klen, dtype=np.int32)
    v_dy_np = np.empty(v_klen, dtype=np.int32)
    v_dx_np = np.empty(v_klen, dtype=np.int32)
    cdef int[:] h_dy = h_dy_np
    cdef int[:] h_dx = h_dx_np
    cdef int[:] v_dy = v_dy_np
    cdef int[:] v_dx = v_dx_np

    cdef int max_steps, s, y, x
    cdef int n_fg = 0
    cdef double ang
    if coarse_step <= 0:
        coarse_step = 2.0
    max_steps = <int>floor(max_angle / coarse_step)

    with nogil:
        # 预处理
        _gaussian_blur_3x3(gray_img, blurred, tmp_buf, H, W)
        _adaptive_threshold_inv(blurred, bin_img, inv_buf, tmp_buf, kern, block_size, C_param, H, W)

        # 多角度开运算
        _run_angle(bin_img, out_h, out_v, eroded_buf,
                   h_dy, h_dx, h_half, h_klen, v_dy, v_dx, v_half, v_klen,
                   H, W, 0.0, tolerance)

        for s in range(1, max_steps + 1):
            ang = s * coarse_step
            _run_angle(bin_img, out_h, out_v, eroded_buf,
                       h_dy, h_dx, h_half, h_klen, v_dy, v_dx, v_half, v_klen,
                       H, W, ang, tolerance)
            _run_angle(bin_img, out_h, out_v, eroded_buf,
                       h_dy, h_dx, h_half, h_klen, v_dy, v_dx, v_half, v_klen,
                       H, W, -ang, tolerance)

        if max_steps * coarse_step < max_angle - 1e-6:
            _run_angle(bin_img, out_h, out_v, eroded_buf,
                       h_dy, h_dx, h_half, h_klen, v_dy, v_dx, v_half, v_klen,
                       H, W, max_angle, tolerance)
            _run_angle(bin_img, out_h, out_v, eroded_buf,
                       h_dy, h_dx, h_half, h_klen, v_dy, v_dx, v_half, v_klen,
                       H, W, -max_angle, tolerance)

        # 合并候选前景并计数
        for y in range(H):
            for x in range(W):
                if out_h[y, x] > 0 or out_v[y, x] > 0:
                    mask[y, x] = 255
                    n_fg += 1

    if n_fg == 0:
        return mask_np, 0.0

    # 2. 8-连通域过滤（剔除孤立文字笔画，分离每个表格与页眉页脚）
    labels_np = np.zeros((H, W), dtype=np.int32)
    queue_np = np.empty(n_fg, dtype=np.int32)
    cdef int[:, :] labels = labels_np
    cdef int[:] queue = queue_np
    cdef int min_header_w = <int>(0.25 * W)
    cdef int min_header_h = <int>(0.35 * H)
    cdef int n_kept

    with nogil:
        n_kept = _filter_components(
            mask, out_h, out_v, labels, queue, H, W, min_header_w, min_header_h
        )

    if n_kept == 0:
        return mask_np, 0.0

    # 3. CSR 分组收集锐利骨架像素（bin_img & out_h/out_v）
    h_counts_np = np.zeros(n_kept + 2, dtype=np.int32)
    v_counts_np = np.zeros(n_kept + 2, dtype=np.int32)
    h_offsets_np = np.zeros(n_kept + 2, dtype=np.int32)
    v_offsets_np = np.zeros(n_kept + 2, dtype=np.int32)
    h_cursor_np = np.empty(n_kept + 2, dtype=np.int32)
    v_cursor_np = np.empty(n_kept + 2, dtype=np.int32)

    cdef int[:] h_counts = h_counts_np
    cdef int[:] v_counts = v_counts_np
    cdef int[:] h_offsets = h_offsets_np
    cdef int[:] v_offsets = v_offsets_np
    cdef int[:] h_cursor = h_cursor_np
    cdef int[:] v_cursor = v_cursor_np

    cdef int cid, p, total_h, total_v

    with nogil:
        for y in range(H):
            for x in range(W):
                cid = labels[y, x]
                if cid > 0:
                    if out_h[y, x] > 0 and bin_img[y, x] > 0:
                        h_counts[cid] += 1
                    if out_v[y, x] > 0 and bin_img[y, x] > 0:
                        v_counts[cid] += 1

        h_offsets[1] = 0
        v_offsets[1] = 0
        for cid in range(1, n_kept + 1):
            h_offsets[cid + 1] = h_offsets[cid] + h_counts[cid]
            v_offsets[cid + 1] = v_offsets[cid] + v_counts[cid]
            h_cursor[cid] = h_offsets[cid]
            v_cursor[cid] = v_offsets[cid]

        total_h = h_offsets[n_kept + 1]
        total_v = v_offsets[n_kept + 1]

    if total_h == 0 and total_v == 0:
        return mask_np, 0.0

    h_ys_np = np.empty(total_h if total_h > 0 else 1, dtype=np.int32)
    h_xs_np = np.empty(total_h if total_h > 0 else 1, dtype=np.int32)
    v_ys_np = np.empty(total_v if total_v > 0 else 1, dtype=np.int32)
    v_xs_np = np.empty(total_v if total_v > 0 else 1, dtype=np.int32)
    cdef int[:] h_ys = h_ys_np
    cdef int[:] h_xs = h_xs_np
    cdef int[:] v_ys = v_ys_np
    cdef int[:] v_xs = v_xs_np

    cdef int max_hw = H if H > W else W
    cdef int offset = <int>floor(max_hw * tan(max_angle * 3.141592653589793 / 180.0)) + 4
    cdef int hist_len = max_hw + 2 * offset + 8
    hist_np = np.empty(hist_len, dtype=np.int32)
    cdef int[:] hist = hist_np

    cdef double best_angle = 0.0
    cdef double best_energy = -1.0
    cdef double e, fine_start, fine_end

    with nogil:
        for y in range(H):
            for x in range(W):
                cid = labels[y, x]
                if cid > 0:
                    if out_h[y, x] > 0 and bin_img[y, x] > 0:
                        p = h_cursor[cid]
                        h_cursor[cid] = p + 1
                        h_ys[p] = y
                        h_xs[p] = x
                    if out_v[y, x] > 0 and bin_img[y, x] > 0:
                        p = v_cursor[cid]
                        v_cursor[cid] = p + 1
                        v_ys[p] = y
                        v_xs[p] = x

        # 4. 分连通域独立投影定角（0.2° 粗扫 + 0.05° 精调）
        ang = -max_angle
        while ang <= max_angle + 1e-6:
            e = _eval_grouped_projection_energy(
                h_ys, h_xs, h_offsets, v_ys, v_xs, v_offsets,
                n_kept, hist, hist_len, offset, H, W, ang
            )
            if e > best_energy:
                best_energy = e
                best_angle = ang
            ang += 0.2

        fine_start = best_angle - 0.3
        if fine_start < -max_angle:
            fine_start = -max_angle
        fine_end = best_angle + 0.3
        if fine_end > max_angle:
            fine_end = max_angle

        ang = fine_start
        while ang <= fine_end + 1e-6:
            e = _eval_grouped_projection_energy(
                h_ys, h_xs, h_offsets, v_ys, v_xs, v_offsets,
                n_kept, hist, hist_len, offset, H, W, ang
            )
            if e > best_energy:
                best_energy = e
                best_angle = ang
            ang += 0.05

    return mask_np, round(best_angle, 2)


import numpy as np
from PIL import Image
from table_extractor import extract_table_mask_and_angle, rgb_to_gray


def process_document(img_path):
    arr = np.asarray(Image.open(img_path))
    gray = rgb_to_gray(arr[:, :, :3]) if arr.ndim == 3 else arr

    # 全自动完成预处理、3种版面表格提取、去噪与精准定角
    mask, angle = extract_table_mask_and_angle(gray, max_angle=10.0)
    return mask, angle