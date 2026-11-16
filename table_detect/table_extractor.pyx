# cython: language_level=3
# cython: boundscheck=False
# cython: wraparound=False
# cython: cdivision=True

import numpy as np
from libc.math cimport tan, sin, cos, floor, exp, fabs


cdef void _gaussian_blur_3x3_and_inv(
    unsigned char[:, :] src,
    unsigned char[:, :] inv_dst,
    float[:, :] tmp,
    int H,
    int W
) noexcept nogil:
    """3x3 可分离高斯模糊 + 反色（要求 H, W > 200）"""
    cdef float k0 = 0.23899426
    cdef float k1 = 0.52201148
    cdef float k2 = 0.23899426
    cdef int y, x

    for y in range(H):
        tmp[y, 0] = k0 * src[y, 0] + k1 * src[y, 0] + k2 * src[y, 1]
        for x in range(1, W - 1):
            tmp[y, x] = k0 * src[y, x - 1] + k1 * src[y, x] + k2 * src[y, x + 1]
        tmp[y, W - 1] = k0 * src[y, W - 2] + k1 * src[y, W - 1] + k2 * src[y, W - 1]

    for x in range(W):
        inv_dst[0, x] = 255 - <unsigned char>floor(
            k0 * tmp[0, x] + k1 * tmp[0, x] + k2 * tmp[1, x] + 0.5
        )
    for y in range(1, H - 1):
        for x in range(W):
            inv_dst[y, x] = 255 - <unsigned char>floor(
                k0 * tmp[y - 1, x] + k1 * tmp[y, x] + k2 * tmp[y + 1, x] + 0.5
            )
    for x in range(W):
        inv_dst[H - 1, x] = 255 - <unsigned char>floor(
            k0 * tmp[H - 2, x] + k1 * tmp[H - 1, x] + k2 * tmp[H - 1, x] + 0.5
        )


cdef void _adaptive_threshold(
    unsigned char[:, :] inv_img,
    unsigned char[:, :] binary_out,
    float[:, :] tmp_buf,
    float[:] kern,
    int block_size,
    int C_param,
    int H,
    int W
) noexcept nogil:
    """1D 可分离高斯自适应二值化（要求 H, W > 200 >= block_size）"""
    cdef int half = block_size // 2
    cdef double sigma = 0.3 * ((block_size - 1) * 0.5 - 1.0) + 0.8
    cdef double s = 0.0
    cdef double d_val
    cdef float acc
    cdef int i, y, x, xx, yy, th

    for i in range(block_size):
        d_val = <double>(i - half)
        kern[i] = <float>exp(-(d_val * d_val) / (2.0 * sigma * sigma))
        s += kern[i]
    for i in range(block_size):
        kern[i] = <float>(kern[i] / s)

    # 横向 1D 卷积
    for y in range(H):
        for x in range(half):
            acc = 0.0
            for i in range(block_size):
                xx = x + i - half
                if xx < 0: xx = 0
                acc += kern[i] * inv_img[y, xx]
            tmp_buf[y, x] = acc

        for x in range(half, W - half):
            acc = 0.0
            for i in range(block_size):
                acc += kern[i] * inv_img[y, x + i - half]
            tmp_buf[y, x] = acc

        for x in range(W - half, W):
            acc = 0.0
            for i in range(block_size):
                xx = x + i - half
                if xx >= W: xx = W - 1
                acc += kern[i] * inv_img[y, xx]
            tmp_buf[y, x] = acc

    # 纵向 1D 卷积 + 阈值化
    for y in range(half):
        for x in range(W):
            acc = 0.0
            for i in range(block_size):
                yy = y + i - half
                if yy < 0: yy = 0
                acc += kern[i] * tmp_buf[yy, x]
            th = <int>floor(acc + 0.5) - C_param
            binary_out[y, x] = 255 if inv_img[y, x] > th else 0

    for y in range(half, H - half):
        for x in range(W):
            acc = 0.0
            for i in range(block_size):
                acc += kern[i] * tmp_buf[y + i - half, x]
            th = <int>floor(acc + 0.5) - C_param
            binary_out[y, x] = 255 if inv_img[y, x] > th else 0

    for y in range(H - half, H):
        for x in range(W):
            acc = 0.0
            for i in range(block_size):
                yy = y + i - half
                if yy >= H: yy = H - 1
                acc += kern[i] * tmp_buf[yy, x]
            th = <int>floor(acc + 0.5) - C_param
            binary_out[y, x] = 255 if inv_img[y, x] > th else 0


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
) noexcept nogil:
    cdef int min_dy = 0, max_dy = 0, min_dx = 0, max_dx = 0
    cdef int k, y, x, yy, xx, ty, tx, keep, matched
    cdef int y_start, y_end, x_start, x_end

    for k in range(k_len):
        if dy[k] < min_dy: min_dy = dy[k]
        if dy[k] > max_dy: max_dy = dy[k]
        if dx[k] < min_dx: min_dx = dx[k]
        if dx[k] > max_dx: max_dx = dx[k]

    y_start = -min_dy
    y_end = H - max_dy
    x_start = -min_dx
    x_end = W - max_dx

    if tol_y == 0 and tol_x == 0:
        for y in range(y_start, y_end):
            for x in range(x_start, x_end):
                if img[y, x] == 0:
                    continue
                keep = 1
                for k in range(1, k_len):
                    if img[y + dy[k], x + dx[k]] == 0:
                        keep = 0
                        break
                if keep:
                    eroded_buf[y, x] = 1
    else:
        for y in range(y_start, y_end):
            for x in range(x_start, x_end):
                if img[y, x] == 0:
                    continue
                keep = 1
                for k in range(1, k_len):
                    yy = y + dy[k]
                    xx = x + dx[k]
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
                        else:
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
                if keep:
                    eroded_buf[y, x] = 1

    for y in range(y_start, y_end):
        for x in range(x_start, x_end):
            if eroded_buf[y, x] != 0:
                eroded_buf[y, x] = 0
                out[y, x] = 255
                for k in range(1, k_len):
                    out[y + dy[k], x + dx[k]] = 255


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
) noexcept nogil:
    cdef double tan_a = tan(angle_deg * (3.141592653589793 / 180.0))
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
    Py_ssize_t[:] queue,
    int H,
    int W,
    int min_inter_span_x,
    int min_inter_span_y,
    bint allow_long_lines,
    int min_long_w,
    int min_long_h
) nogil:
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

    cdef Py_ssize_t head, tail, pos, i
    cdef Py_ssize_t W_ll = W
    cdef int y, x, cy, cx, ny, nx, d
    cdef int min_y, max_y, min_x, max_x
    cdef int inter_min_y, inter_max_y, inter_min_x, inter_max_x
    cdef int intersections, keep
    cdef int kept_id = 0

    for y in range(H):
        for x in range(W):
            if mask[y, x] > 0 and labels[y, x] == 0:
                labels[y, x] = -1
                head = 0
                tail = 1
                queue[0] = y * W_ll + x

                min_y = y; max_y = y
                min_x = x; max_x = x
                inter_min_y = H; inter_max_y = -1
                inter_min_x = W; inter_max_x = -1
                intersections = 0

                while head < tail:
                    pos = queue[head]
                    head += 1
                    cy = <int>(pos // W_ll)
                    cx = <int>(pos % W_ll)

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
                                labels[ny, nx] = -1
                                queue[tail] = ny * W_ll + nx
                                tail += 1

                keep = 0
                if intersections >= 2:
                    if (inter_max_x - inter_min_x >= min_inter_span_x and
                            inter_max_y - inter_min_y >= min_inter_span_y):
                        keep = 1
                if keep == 0 and allow_long_lines:
                    if (max_x - min_x + 1 >= min_long_w or
                            max_y - min_y + 1 >= min_long_h):
                        keep = 1

                if keep:
                    kept_id += 1
                    for i in range(tail):
                        pos = queue[i]
                        labels[<int>(pos // W_ll), <int>(pos % W_ll)] = kept_id
                else:
                    for i in range(tail):
                        pos = queue[i]
                        cy = <int>(pos // W_ll)
                        cx = <int>(pos % W_ll)
                        labels[cy, cx] = 0
                        mask[cy, cx] = 0

    return kept_id


cdef void _eval_grouped_normal_projection(
    int[:] h_ys, int[:] h_xs, int[:] h_offsets,
    int[:] v_ys, int[:] v_xs, int[:] v_offsets,
    int n_kept,
    double[:] hist, int offset,
    int H, int W,
    double angle_deg,
    double *out_eh,
    double *out_ev
) noexcept nogil:
    cdef double rad = angle_deg * (3.141592653589793 / 180.0)
    cdef double c = cos(rad)
    cdef double s = sin(rad)
    cdef int cid, i, b0, start, end, min_b, max_b
    cdef double val, frac, hv
    cdef int h_span = H + 2 * offset + 4
    cdef int v_span = W + 2 * offset + 4
    cdef double eh = 0.0
    cdef double ev = 0.0

    for cid in range(1, n_kept + 1):
        start = h_offsets[cid]
        end = h_offsets[cid + 1]
        if end > start:
            min_b = h_span
            max_b = -1
            for i in range(start, end):
                val = offset + h_ys[i] * c - h_xs[i] * s
                b0 = <int>floor(val)
                frac = val - b0
                if 0 <= b0 and b0 + 1 < h_span:
                    hist[b0] += 1.0 - frac
                    hist[b0 + 1] += frac
                    if b0 < min_b: min_b = b0
                    if b0 + 1 > max_b: max_b = b0 + 1
            for i in range(min_b, max_b + 1):
                hv = hist[i]
                if hv > 0.0:
                    eh += hv * hv
                    hist[i] = 0.0

        start = v_offsets[cid]
        end = v_offsets[cid + 1]
        if end > start:
            min_b = v_span
            max_b = -1
            for i in range(start, end):
                val = offset + v_xs[i] * c + v_ys[i] * s
                b0 = <int>floor(val)
                frac = val - b0
                if 0 <= b0 and b0 + 1 < v_span:
                    hist[b0] += 1.0 - frac
                    hist[b0 + 1] += frac
                    if b0 < min_b: min_b = b0
                    if b0 + 1 > max_b: max_b = b0 + 1
            for i in range(min_b, max_b + 1):
                hv = hist[i]
                if hv > 0.0:
                    ev += hv * hv
                    hist[i] = 0.0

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
    unsigned char[:, :] gray_img,
    double max_angle=10.0,
    double coarse_step=1.5,
    int tolerance=0,
    int block_size=15,
    int C_param=-2,
    bint keep_header_footer=True
):
    """
    输入 cv2 灰度图 (uint8, H>200, W>200)，返回 (mask, angle)
    """
    cdef Py_ssize_t H_raw = gray_img.shape[0]
    cdef Py_ssize_t W_raw = gray_img.shape[1]

    if H_raw <= 200 or W_raw <= 200 or H_raw > 2147483647 or W_raw > 2147483647:
        raise ValueError(f"Invalid image shape ({H_raw}, {W_raw}), expected > 200x200")
    if not (0.0 <= max_angle <= 45.0):
        raise ValueError(f"max_angle must be in [0.0, 45.0], got {max_angle}")
    if not (coarse_step > 0.0):
        raise ValueError(f"coarse_step must be > 0, got {coarse_step}")

    cdef int H = <int>H_raw
    cdef int W = <int>W_raw

    if tolerance < 0:
        tolerance = 0
    if block_size < 3:
        block_size = 3
    elif block_size > 199:
        block_size = 199
    if block_size % 2 == 0:
        block_size += 1

    cdef int min_hw = H if H < W else W
    cdef int h_len = W // 28
    cdef int v_len = min_hw // 35
    if h_len < 25: h_len = 25
    elif h_len > 80: h_len = 80
    if v_len < 20: v_len = 20
    elif v_len > 45: v_len = 45

    cdef int h_half = h_len // 2
    cdef int v_half = v_len // 2
    cdef int h_klen = 2 * h_half + 1
    cdef int v_klen = 2 * v_half + 1

    inv_np = np.empty((H, W), dtype=np.uint8)
    bin_np = np.empty((H, W), dtype=np.uint8)
    tmp_f_np = np.empty((H, W), dtype=np.float32)
    kern_np = np.empty(block_size, dtype=np.float32)

    mask_np = np.zeros((H, W), dtype=np.uint8)
    out_h_np = np.zeros((H, W), dtype=np.uint8)
    out_v_np = np.zeros((H, W), dtype=np.uint8)
    eroded_np = np.zeros((H, W), dtype=np.uint8)

    cdef unsigned char[:, :] inv_buf = inv_np
    cdef unsigned char[:, :] bin_img = bin_np
    cdef float[:, :] tmp_buf = tmp_f_np
    cdef float[:] kern = kern_np
    cdef unsigned char[:, :] mask = mask_np
    cdef unsigned char[:, :] out_h = out_h_np
    cdef unsigned char[:, :] out_v = out_v_np
    cdef unsigned char[:, :] eroded_buf = eroded_np

    h_dy_np = np.empty(h_klen, dtype=np.int32)
    h_dx_np = np.empty(h_klen, dtype=np.int32)
    v_dy_np = np.empty(v_klen, dtype=np.int32)
    v_dx_np = np.empty(v_klen, dtype=np.int32)
    cdef int[:] h_dy = h_dy_np
    cdef int[:] h_dx = h_dx_np
    cdef int[:] v_dy = v_dy_np
    cdef int[:] v_dx = v_dx_np

    cdef int max_steps = <int>floor(max_angle / coarse_step)
    cdef int s, y, x
    cdef Py_ssize_t n_fg = 0
    cdef double ang

    # ---------------- Stage 1: 预处理 + 多角度候选提取 ----------------
    with nogil:
        _gaussian_blur_3x3_and_inv(gray_img, inv_buf, tmp_buf, H, W)
        _adaptive_threshold(inv_buf, bin_img, tmp_buf, kern, block_size, C_param, H, W)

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
    queue_np = np.empty(n_fg, dtype=np.intp)
    cdef int[:, :] labels = labels_np
    cdef Py_ssize_t[:] queue = queue_np
    cdef int min_inter_x = 15
    cdef int min_inter_y = 12
    cdef int min_long_w = <int>(0.55 * W)
    cdef int min_long_h = <int>(0.55 * H)
    cdef int n_kept = 0

    with nogil:
        n_kept = _filter_components(
            mask, out_h, out_v, labels, queue, H, W,
            min_inter_x, min_inter_y, False, min_long_w, min_long_h
        )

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

    h_ys_np = np.empty(total_h if total_h > 0 else 1, dtype=np.int32)
    h_xs_np = np.empty(total_h if total_h > 0 else 1, dtype=np.int32)
    v_ys_np = np.empty(total_v if total_v > 0 else 1, dtype=np.int32)
    v_xs_np = np.empty(total_v if total_v > 0 else 1, dtype=np.int32)
    cdef int[:] h_ys = h_ys_np
    cdef int[:] h_xs = h_xs_np
    cdef int[:] v_ys = v_ys_np
    cdef int[:] v_xs = v_xs_np

    cdef int max_hw = H if H > W else W
    cdef int offset = <int>floor(max_hw * sin(max_angle * (3.141592653589793 / 180.0))) + 4
    cdef int hist_len = max_hw + 2 * offset + 8
    hist_np = np.zeros(hist_len, dtype=np.float64)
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
                n_kept, hist, offset, H, W, ang, &eh_val, &ev_val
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
            best_angle = angle_h if peak_eh >= peak_ev else angle_v

    # ---------------- Stage 3: 精定角单角度重提取 ----------------
    cdef Py_ssize_t n_fg3 = 0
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

        if n_fg3 == 0 and tolerance == 0:
            _run_angle(bin_img, out_h, out_v, eroded_buf,
                       h_dy, h_dx, h_half, h_klen, v_dy, v_dx, v_half, v_klen,
                       H, W, best_angle, 1)
            for y in range(H):
                for x in range(W):
                    if out_h[y, x] > 0 or out_v[y, x] > 0:
                        mask[y, x] = 255
                        n_fg3 += 1

    if n_fg3 > n_fg:
        queue_np = np.empty(n_fg3, dtype=np.intp)
        queue = queue_np

    if n_fg3 > 0:
        with nogil:
            _filter_components(
                mask, out_h, out_v, labels, queue, H, W,
                min_inter_x, min_inter_y, keep_header_footer, min_long_w, min_long_h
            )

    return mask_np, round(best_angle, 2)