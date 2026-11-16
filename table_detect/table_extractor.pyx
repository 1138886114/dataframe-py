# cython: language_level=3
# cython: boundscheck=False
# cython: wraparound=False
# cython: cdivision=True

import numpy as np
from libc.math cimport tan, sin, cos, floor, exp, fabs

ctypedef fused img_t:
    unsigned char
    unsigned int
    int


def rgb_to_gray(unsigned char[:, :, :] img, bint is_bgr=False):
    """RGB/BGR 转 uint8 灰度图（替代 cv2.cvtColor）"""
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
    """
    改进版稀疏开运算：
    1. 中心点 (y, x) 严格匹配，不参与容差 -> 背景 1 次判断直接退出，且线条绝不向外膨胀加粗
    2. 其余偏移点支持可选法向容差 (tol_y / tol_x)
    """
    cdef int y, x, k, yy, xx, ty, tx, keep, matched

    for y in range(H):
        for x in range(W):
            if img[y, x] == 0:
                eroded_buf[y, x] = 0
                continue

            keep = 1
            for k in range(1, k_len):
                yy = y + dy[k]
                xx = x + dx[k]
                if yy < 0 or yy >= H or xx < 0 or xx >= W:
                    keep = 0
                    break
                if img[yy, xx] == 0:
                    if tol_y > 0:
                        matched = 0
                        for ty in range(1, tol_y + 1):
                            if yy - ty >= 0 and img[yy - ty, xx] > 0:
                                matched = 1
                                break
                            if yy + ty < H and img[yy + ty, xx] > 0:
                                matched = 1
                                break
                        if matched == 0:
                            keep = 0
                            break
                    elif tol_x > 0:
                        matched = 0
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
                    else:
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
    """
    修复 P0 符号 Bug：顺时针偏转 angle_deg > 0 时
    - 横线向右下倾：dy = +d * tan(angle)
    - 竖线向左下倾：dx = -d * tan(angle)
    """
    cdef double deg2rad = 3.141592653589793 / 180.0
    cdef double tan_a = tan(angle_deg * deg2rad)
    cdef int idx, d

    # 横线核（从中心向外排序）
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

    # 竖线核（符号取反：dx = -d * tan_a）
    v_dy[0] = 0
    v_dx[0] = 0
    idx = 1
    for d in range(1, v_half + 1):
        v_dy[idx] = d
        v_dx[idx] = <int>floor(-d * tan_a + 0.5)
        idx += 1
        v_dy[idx] = -d
        v_dx[idx] = <int>floor(d * tan_a + 0.5)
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
    int min_inter_span_x,
    int min_inter_span_y,
    bint allow_long_lines,
    int min_long_w,
    int min_long_h
) nogil:
    """
    强拓扑过滤：
    1. 表格判断：必须既有横线又有竖线，且交叉点分布跨度 (inter_span_x, inter_span_y) 满足多行多列结构，
       彻底排除单拐角 L/T/+ 形文字笔画
    2. 长线判断（如页眉页脚）：仅当 allow_long_lines=True 且跨度达到阈值时保留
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
    cdef int inter_min_y, inter_max_y, inter_min_x, inter_max_x
    cdef int intersections, keep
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
                inter_min_y = H; inter_max_y = -1
                inter_min_x = W; inter_max_x = -1
                intersections = 0

                while head < tail:
                    pos = queue[head]
                    head += 1
                    cy = pos // W
                    cx = pos % W

                    if cy < min_y: min_y = cy
                    if cy > max_y: max_y = cy
                    if cx < min_x: min_x = cx
                    if cx > max_x: max_x = cx

                    if out_h[cy, cx] > 0 and out_v[cy, cx] > 0:
                        intersections += 1
                        if cy < inter_min_y: inter_min_y = cy
                        if cy > inter_max_y: inter_max_y = cy
                        if cx < inter_min_x: inter_min_x = cx
                        if cx > inter_max_x: inter_max_x = cx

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

                keep = 0
                if intersections >= 2:
                    if (inter_max_x - inter_min_x >= min_inter_span_x and
                            inter_max_y - inter_min_y >= min_inter_span_y):
                        keep = 1
                if keep == 0 and allow_long_lines:
                    if bbox_w >= min_long_w or bbox_h >= min_long_h:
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


cdef void _eval_grouped_normal_projection(
    int[:] h_ys, int[:] h_xs, int[:] h_offsets,
    int[:] v_ys, int[:] v_xs, int[:] v_offsets,
    int n_kept,
    double[:] hist, int hist_len, int offset,
    int H, int W,
    double angle_deg,
    double *out_eh,
    double *out_ev
) nogil:
    """
    法向参数化 + 软投票 + 分连通域独立投影
    横线：b = y * cos(θ) - x * sin(θ)
    竖线：b = x * cos(θ) + y * sin(θ)
    """
    cdef double deg2rad = 3.141592653589793 / 180.0
    cdef double rad = angle_deg * deg2rad
    cdef double c = cos(rad)
    cdef double s = sin(rad)
    cdef int cid, i, b0, start, end
    cdef double val, frac, hv
    cdef int h_span = H + 2 * offset + 4
    cdef int v_span = W + 2 * offset + 4
    cdef double eh = 0.0
    cdef double ev = 0.0

    if h_span > hist_len:
        h_span = hist_len
    if v_span > hist_len:
        v_span = hist_len

    for cid in range(1, n_kept + 1):
        start = h_offsets[cid]
        end = h_offsets[cid + 1]
        if end > start:
            for i in range(h_span):
                hist[i] = 0.0
            for i in range(start, end):
                val = offset + h_ys[i] * c - h_xs[i] * s
                b0 = <int>floor(val)
                frac = val - b0
                if 0 <= b0 and b0 + 1 < h_span:
                    hist[b0] += 1.0 - frac
                    hist[b0 + 1] += frac
            for i in range(h_span):
                hv = hist[i]
                if hv > 0.0:
                    eh += hv * hv

        start = v_offsets[cid]
        end = v_offsets[cid + 1]
        if end > start:
            for i in range(v_span):
                hist[i] = 0.0
            for i in range(start, end):
                val = offset + v_xs[i] * c + v_ys[i] * s
                b0 = <int>floor(val)
                frac = val - b0
                if 0 <= b0 and b0 + 1 < v_span:
                    hist[b0] += 1.0 - frac
                    hist[b0 + 1] += frac
            for i in range(v_span):
                hv = hist[i]
                if hv > 0.0:
                    ev += hv * hv

    out_eh[0] = eh
    out_ev[0] = ev


cdef double _parabolic_refine(double[:] arr, int n, int idx, double start_ang, double step) nogil:
    cdef double y0, y1, y2, denom, delta
    cdef double ang = start_ang + idx * step
    if idx <= 0 or idx >= n - 1:
        return ang
    y0 = arr[idx - 1]
    y1 = arr[idx]
    y2 = arr[idx + 1]
    denom = y0 - 2.0 * y1 + y2
    if fabs(denom) < 1e-12:
        return ang
    delta = 0.5 * (y0 - y2) / denom
    if delta < -0.5:
        delta = -0.5
    elif delta > 0.5:
        delta = 0.5
    return ang + delta * step


def extract_table_mask_and_angle(
    img_t[:, :] gray_img,
    double max_angle=10.0,
    double coarse_step=1.5,
    int tolerance=0,
    int block_size=15,
    int C_param=-2,
    bint keep_header_footer=True
):
    """
    全自动表格提取与精定角（无 OpenCV）：
    Stage 1: 多角度形态学候选线提取（默认 tolerance=0，中心严格匹配）
    Stage 2: 表格拓扑过滤 + 横竖分离的法向软投票分连通域投影 + 抛物线亚步长拟合定角
    Stage 3: 仅用精定角 best_angle 单角度重提取，彻底消除跨角度伪线与伪交点

    参数:
        gray_img: 二维灰度图 (uint8 / uint32)
        max_angle: 最大扫描倾斜角（正负对称）
        coarse_step: 第一阶段扫描角度步长（默认 1.5°）
        tolerance: 容差（默认 0，线条最锐利；若输入极细 1px 线可设为 1）
        keep_header_footer: 最终 mask 是否保留同倾角的页眉/页脚长线（>= 0.55*W）

    返回:
        (mask, angle): 最终干净的表格掩膜 与 精确顺时针偏转角度（度）
    """
    cdef int H = gray_img.shape[0]
    cdef int W = gray_img.shape[1]
    mask_np = np.zeros((H, W), dtype=np.uint8)
    if H == 0 or W == 0:
        return mask_np, 0.0

    if block_size % 2 == 0:
        block_size += 1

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
        coarse_step = 1.5
    max_steps = <int>floor(max_angle / coarse_step)

    # ---------------- Stage 1: 预处理 + 多角度候选提取 ----------------
    with nogil:
        _gaussian_blur_3x3(gray_img, blurred, tmp_buf, H, W)
        _adaptive_threshold_inv(blurred, bin_img, inv_buf, tmp_buf, kern, block_size, C_param, H, W)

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

        for y in range(H):
            for x in range(W):
                if out_h[y, x] > 0 or out_v[y, x] > 0:
                    mask[y, x] = 255
                    n_fg += 1

    if n_fg == 0:
        return mask_np, 0.0

    # ---------------- Stage 2: 强表格过滤 + 分离精定角 ----------------
    labels_np = np.zeros((H, W), dtype=np.int32)
    queue_np = np.empty(n_fg, dtype=np.int32)
    cdef int[:, :] labels = labels_np
    cdef int[:] queue = queue_np
    cdef int min_inter_x = 15
    cdef int min_inter_y = 12
    cdef int min_long_w = <int>(0.55 * W)
    cdef int min_long_h = <int>(0.55 * H)
    cdef int n_kept = 0

    with nogil:
        # 先仅保留真正的表格网格（禁止长横线参与，防止下划线干扰）
        n_kept = _filter_components(
            mask, out_h, out_v, labels, queue, H, W,
            min_inter_x, min_inter_y, False, min_long_w, min_long_h
        )

    # 若页面完全没有交叉表格，再尝试回退到超长直线（如纯页眉/页脚）
    if n_kept == 0:
        with nogil:
            for y in range(H):
                for x in range(W):
                    if out_h[y, x] > 0 or out_v[y, x] > 0:
                        mask[y, x] = 255
            n_kept = _filter_components(
                mask, out_h, out_v, labels, queue, H, W,
                min_inter_x, min_inter_y, True, min_long_w, min_long_h
            )
        if n_kept == 0:
            return mask_np, 0.0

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
    cdef int offset = <int>floor(max_hw * sin(max_angle * 3.141592653589793 / 180.0)) + 4
    cdef int hist_len = max_hw + 2 * offset + 8
    hist_np = np.empty(hist_len, dtype=np.float64)
    cdef double[:] hist = hist_np

    cdef double proj_step = 0.2
    cdef int n_proj = <int>floor((2.0 * max_angle) / proj_step + 0.5) + 1
    eh_arr_np = np.empty(n_proj, dtype=np.float64)
    ev_arr_np = np.empty(n_proj, dtype=np.float64)
    cdef double[:] eh_arr = eh_arr_np
    cdef double[:] ev_arr = ev_arr_np

    cdef int m, idx_h = 0, idx_v = 0
    cdef double eh_val = 0.0, ev_val = 0.0
    cdef double peak_eh = -1.0, peak_ev = -1.0
    cdef double angle_h = 0.0, angle_v = 0.0, best_angle = 0.0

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

        for m in range(n_proj):
            ang = -max_angle + m * proj_step
            _eval_grouped_normal_projection(
                h_ys, h_xs, h_offsets, v_ys, v_xs, v_offsets,
                n_kept, hist, hist_len, offset, H, W, ang, &eh_val, &ev_val
            )
            eh_arr[m] = eh_val
            ev_arr[m] = ev_val
            if eh_val > peak_eh:
                peak_eh = eh_val
                idx_h = m
            if ev_val > peak_ev:
                peak_ev = ev_val
                idx_v = m

        angle_h = _parabolic_refine(eh_arr, n_proj, idx_h, -max_angle, proj_step)
        angle_v = _parabolic_refine(ev_arr, n_proj, idx_v, -max_angle, proj_step)

        if peak_eh <= 0.0 and peak_ev <= 0.0:
            best_angle = 0.0
        elif peak_eh <= 0.0:
            best_angle = angle_v
        elif peak_ev <= 0.0:
            best_angle = angle_h
        elif fabs(angle_h - angle_v) <= 1.0:
            best_angle = (peak_eh * angle_h + peak_ev * angle_v) / (peak_eh + peak_ev)
        else:
            # 存在轻微差异时，以高能量（更长、更多线条）的主导方向为准
            best_angle = angle_h if peak_eh >= peak_ev else angle_v

    # ---------------- Stage 3: 精定角单角度重提取（彻底去除跨角度伪线条） ----------------
    cdef int n_fg3 = 0
    with nogil:
        for y in range(H):
            for x in range(W):
                out_h[y, x] = 0
                out_v[y, x] = 0
                mask[y, x] = 0
                labels[y, x] = 0

        _run_angle(bin_img, out_h, out_v, eroded_buf,
                   h_dy, h_dx, h_half, h_klen, v_dy, v_dx, v_half, v_klen,
                   H, W, best_angle, tolerance)

        for y in range(H):
            for x in range(W):
                if out_h[y, x] > 0 or out_v[y, x] > 0:
                    mask[y, x] = 255
                    n_fg3 += 1

    if n_fg3 > n_fg:
        queue_np = np.empty(n_fg3, dtype=np.int32)
        queue = queue_np

    if n_fg3 > 0:
        with nogil:
            _filter_components(
                mask, out_h, out_v, labels, queue, H, W,
                min_inter_x, min_inter_y, keep_header_footer, min_long_w, min_long_h
            )

    return mask_np, round(best_angle, 2)