import cv2
import numpy as np
import pandas as pd
import subprocess
import sys


def _append_draw(paths, last_end, points):
    """追加一段绘制路径（is_travel=False）。

    若上一段末尾 last_end 不为空，则先插入一段抬笔空走（is_travel=True）。
    返回新的 last_end（本段绘制路径的终点）。
    """
    if not points:
        return last_end
    if last_end is not None:
        if (last_end[0] != points[0][0]) or (last_end[1] != points[0][1]):
            paths.append(([last_end, points[0]], True))
    paths.append((points, False))
    return points[-1]


def _paths_from_contours(contours, min_area, paths, last_end):
    """将一组轮廓转为闭合绘制路径。面积 <= min_area 的轮廓被忽略。"""
    for cnt in contours:
        if cv2.contourArea(cnt) <= min_area:
            continue
        contour_points = [(float(p[0][0]), float(p[0][1])) for p in cnt]
        contour_points.append(contour_points[0])   # 闭合
        last_end = _append_draw(paths, last_end, contour_points)
    return last_end


def _scanline_segments_at_row(binary, y, width, segment_inset_px=0):
    """取第 y 行与 mask 相交的水平线段；segment_inset_px>0 时两端各内缩该像素。"""
    segments = []
    x = 0
    while x < width:
        if binary[y, x]:
            start_x = x
            while x < width and binary[y, x]:
                x += 1
            if segment_inset_px > 0:
                shrunk = _shrink_horizontal_segment(start_x, x, segment_inset_px)
                if shrunk is not None:
                    segments.append(shrunk)
            else:
                segments.append((start_x, x))
        else:
            x += 1
    return segments


def _fill_monotonic(binary, height, width, line_spacing, paths, last_end, segment_inset_px=0):
    """单向平行线填充：每行同向（默认左→右），不在行末做 180° 折返。

    行间到下一行起点用抬笔空走连接，适合毛刷/胶阀（避免之字形每行反向）。
    segment_inset_px: 与 outline_first 联用时，每段左右各内缩（通常=笔径像素）。
    """
    for y in range(0, height, line_spacing):
        segments = _scanline_segments_at_row(binary, y, width, segment_inset_px)
        if not segments:
            continue

        segments.sort(key=lambda s: s[0])
        for start_x, end_x in segments:
            seg_points = [(float(start_x), float(y)), (float(end_x), float(y))]
            last_end = _append_draw(paths, last_end, seg_points)
    return last_end


def _fill_zigzag(binary, height, width, line_spacing, paths, last_end, segment_inset_px=0):
    """水平扫描线之字形填充（奇偶行反向），自动避开白色孔洞。

    segment_inset_px: 先描边时，每段触及区域左右边界处各内缩一个笔径。
    """
    for line_idx, y in enumerate(range(0, height, line_spacing)):
        segments = _scanline_segments_at_row(binary, y, width, segment_inset_px)
        if not segments:
            continue

        reverse = (line_idx % 2 == 1)
        segments.sort(key=lambda s: s[0])
        if reverse:
            segments.reverse()

        for start_x, end_x in segments:
            if reverse:
                seg_points = [(float(end_x), float(y)), (float(start_x), float(y))]
            else:
                seg_points = [(float(start_x), float(y)), (float(end_x), float(y))]
            last_end = _append_draw(paths, last_end, seg_points)
    return last_end


def _fill_concentric(binary, line_spacing, min_area, paths, last_end):
    """同心环填充：由外向内逐圈侵蚀 mask，每圈取轮廓作为闭环路径。

    转弯沿边界缓变，避免之字形的行内 180 度折返，对毛刷/涂胶更友好。
    侵蚀半径取 line_spacing，使相邻环间距约等于笔尖/胶嘴直径。
    """
    mask = binary.copy()
    radius = max(1, int(line_spacing))
    ksize = 2 * radius + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))

    # 安全上限：最多侵蚀到图像较短边耗尽，避免极端情况下的死循环
    max_iters = max(1, max(binary.shape) // radius + 2)

    for _ in range(max_iters):
        contours, _hierarchy = cv2.findContours(
            mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE
        )
        valid = [c for c in contours if cv2.contourArea(c) > min_area]
        if not valid:
            break
        last_end = _paths_from_contours(valid, min_area, paths, last_end)
        mask = cv2.erode(mask, kernel, iterations=1)
        if cv2.countNonZero(mask) == 0:
            break
    return last_end


def _rgb_to_hex(r, g, b):
    return f"#{int(r):02x}{int(g):02x}{int(b):02x}"


def _parse_color(value):
    """解析 '#RRGGBB' 或 (r,g,b) 为元组。"""
    if isinstance(value, str):
        s = value.strip().lstrip("#")
        if len(s) != 6:
            raise ValueError(f"颜色格式无效: {value!r}")
        return (int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16))
    if isinstance(value, (tuple, list)) and len(value) == 3:
        return tuple(int(c) for c in value)
    raise ValueError(f"颜色格式无效: {value!r}")


def _mask_for_color(color_img, target_rgb, tolerance=0):
    """从 RGB 图中提取某一调色板颜色的二值 mask（255=该色区域）。"""
    tr, tg, tb = target_rgb
    if tolerance <= 0:
        match = (
            (color_img[:, :, 0] == tr)
            & (color_img[:, :, 1] == tg)
            & (color_img[:, :, 2] == tb)
        )
    else:
        diff = np.abs(color_img.astype(np.int16) - np.array([tr, tg, tb], dtype=np.int16))
        match = np.all(diff <= tolerance, axis=2)
    return (match.astype(np.uint8) * 255)


def _preprocess_binary_mask(binary, morph=True):
    """闭运算 + 轻微膨胀，与单图层流程一致。"""
    if not morph:
        return binary
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=1)
    binary = cv2.dilate(binary, kernel, iterations=1)
    return binary


def _binary_for_fill(binary, line_spacing, outline_first, fill_inset_px=None):
    """先描边再填充时，将填充区域向内缩进约一个笔径，避免与轮廓带重叠。

    fill_inset_px: 内缩像素数，默认等于 line_spacing（与 pen_diameter_mm 对应）。
    """
    if not outline_first:
        return binary
    inset = max(1, int(fill_inset_px if fill_inset_px is not None else line_spacing))
    ksize = 2 * inset + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    eroded = cv2.erode(binary, kernel, iterations=1)
    return eroded


def _shrink_horizontal_segment(start_x, end_x, inset_px):
    """扫描线段两端各内缩 inset_px（一个笔径），过短则丢弃。"""
    s = int(start_x) + inset_px
    e = int(end_x) - inset_px
    if e <= s:
        return None
    return s, e


def _apply_fill(
    binary,
    height,
    width,
    line_spacing,
    min_area,
    fill_mode,
    paths,
    last_end,
    outline_first=False,
    fill_inset_px=None,
):
    fill_mode = fill_mode.lower()
    fill_binary = _binary_for_fill(binary, line_spacing, outline_first, fill_inset_px)

    if fill_mode == "zigzag":
        return _fill_zigzag(fill_binary, height, width, line_spacing, paths, last_end)
    if fill_mode == "monotonic":
        return _fill_monotonic(fill_binary, height, width, line_spacing, paths, last_end)
    if fill_mode == "concentric":
        return _fill_concentric(fill_binary, line_spacing, min_area, paths, last_end)
    raise ValueError(
        f'fill_mode 必须是 "zigzag"、"monotonic" 或 "concentric"，收到: {fill_mode!r}'
    )


def _generate_paths_from_binary(
    binary,
    height,
    width,
    line_spacing,
    min_area,
    fill_mode,
    outline_first,
    fill_inset_px=None,
):
    contours, _hierarchy = cv2.findContours(
        binary, cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE
    )
    valid_contours = [cnt for cnt in contours if cv2.contourArea(cnt) > min_area]

    paths = []
    last_end = None
    if outline_first:
        last_end = _paths_from_contours(valid_contours, min_area, paths, last_end)
    last_end = _apply_fill(
        binary,
        height,
        width,
        line_spacing,
        min_area,
        fill_mode,
        paths,
        last_end,
        outline_first=outline_first,
        fill_inset_px=fill_inset_px,
    )
    return paths, valid_contours


def _paths_to_dataframe(
    paths,
    scale_x_m,
    scale_y_m,
    draw_rgb=(0, 0, 0),
    layer_name=None,
):
    """将 paths 转为 DataFrame。绘制段用 draw_rgb，空走=白。"""
    dr, dg, db = draw_rgb
    draw_hex = _rgb_to_hex(dr, dg, db)
    points = []
    t = 0.0
    for path, is_travel in paths:
        if is_travel:
            color = "#ffffff"
            r, g, b = 255, 255, 255
        else:
            color = draw_hex
            r, g, b = dr, dg, db
        for (px, py) in path:
            row = {
                "time": t,
                "x": px * scale_x_m,
                "y": py * scale_y_m,
                "r": r,
                "g": g,
                "b": b,
                "color_hex": color,
            }
            if layer_name is not None:
                row["layer"] = layer_name
            points.append(row)
            t += 0.01
    return pd.DataFrame(points)


def _count_direction_reversals(paths):
    """统计绘制路径中相邻方向点积 < 0 的次数，用于对比折返剧烈程度。"""
    reversals = 0
    for path, is_travel in paths:
        if is_travel or len(path) < 3:
            continue
        for i in range(len(path) - 2):
            ax = path[i + 1][0] - path[i][0]
            ay = path[i + 1][1] - path[i][1]
            bx = path[i + 2][0] - path[i + 1][0]
            by = path[i + 2][1] - path[i + 1][1]
            if ax * bx + ay * by < 0:
                reversals += 1
    return reversals


def generate_fill_trajectories_v8(
    binary_img_path: str,
    line_spacing: int = None,
    scale: float = 0.001,
    output_csv: str = "trajectory_colored_v14.csv",
    min_area: int = 50,
    travel_threshold: float = 12.0,      # 兼容参数：v8.1 开始优先使用显式抬笔段标记
    pen_diameter_mm: float = 0.5,
    target_width_mm: float = None,
    target_height_mm: float = None,
    keep_aspect: bool = True,
    fill_mode: str = "zigzag",           # "zigzag" | "monotonic" | "concentric"
    outline_first: bool = None,          # None=自动：zigzag/monotonic→True，concentric→False
    fill_inset_px: int = None,           # 先描边后填充时内缩像素，默认=line_spacing(一笔径)
    export_gif: bool = False,
    gif_path: str = "trajectory_anim.gif",
    gif_linewidth: float = 1.0,
    gif_point_size: float = 4.0,
    gif_fps: int = 30,
    gif_step: int = 3,
    debug: bool = True,
    debug_overlay_path: str = "debug_trajectory_overlay.png",
):
    # 1. 读取图片并生成二值 mask
    color_img = cv2.imread(binary_img_path)
    if color_img is None:
        raise FileNotFoundError(f"无法读取图片: {binary_img_path}")
    color_img = cv2.cvtColor(color_img, cv2.COLOR_BGR2RGB)
    height, width = color_img.shape[:2]

    # 1.1 建立像素 -> 物理尺寸映射
    # 默认兼容旧逻辑：scale 表示米/像素
    scale_x_m = scale
    scale_y_m = scale

    if target_width_mm is not None and target_height_mm is not None:
        sx = (target_width_mm / width) / 1000.0
        sy = (target_height_mm / height) / 1000.0
        if keep_aspect:
            s = min(sx, sy)
            scale_x_m = s
            scale_y_m = s
        else:
            scale_x_m = sx
            scale_y_m = sy
    elif target_width_mm is not None:
        s = (target_width_mm / width) / 1000.0
        scale_x_m = s
        scale_y_m = s
    elif target_height_mm is not None:
        s = (target_height_mm / height) / 1000.0
        scale_x_m = s
        scale_y_m = s

    mm_per_pixel_x = scale_x_m * 1000.0
    mm_per_pixel_y = scale_y_m * 1000.0

    # 若未手动指定 line_spacing，则根据笔尖直径自动换算扫描间距
    if line_spacing is None:
        line_spacing = max(1, int(round(pen_diameter_mm / mm_per_pixel_y)))
    else:
        line_spacing = max(1, int(line_spacing))

    img_gray = cv2.cvtColor(color_img, cv2.COLOR_RGB2GRAY)
    _, binary = cv2.threshold(img_gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    binary = (binary > 128).astype(np.uint8) * 255
    binary = _preprocess_binary_mask(binary)

    fill_mode = fill_mode.lower()
    if outline_first is None:
        outline_first = fill_mode in ("zigzag", "monotonic")

    paths, valid_contours = _generate_paths_from_binary(
        binary,
        height,
        width,
        line_spacing,
        min_area,
        fill_mode,
        outline_first,
        fill_inset_px=fill_inset_px,
    )

    if debug:
        cv2.imwrite("debug_binary_clean.png", binary.astype(np.uint8) * 255)
        if outline_first:
            fill_mask = _binary_for_fill(binary, line_spacing, True, fill_inset_px)
            cv2.imwrite("debug_binary_fill_inset.png", fill_mask)
        print(f"找到 {len(valid_contours)} 个轮廓（已包含内外嵌套孔洞）")

    df = _paths_to_dataframe(paths, scale_x_m, scale_y_m)
    reversals = _count_direction_reversals(paths)

    # 兼容逻辑：若路径中无显式抬笔段，可回退到距离阈值法
    # 当前实现里 paths 已显式标注，通常不会进入回退分支。
    has_explicit_travel = (df["color_hex"] == "#ffffff").any()
    if (not has_explicit_travel) and len(df) > 1:
        avg_scale_m = (scale_x_m + scale_y_m) / 2.0
        for i in range(len(df) - 1):
            dx = df.loc[i + 1, "x"] - df.loc[i, "x"]
            dy = df.loc[i + 1, "y"] - df.loc[i, "y"]
            dist_pixels = ((dx**2 + dy**2)**0.5) / avg_scale_m
            if dist_pixels > travel_threshold:
                df.loc[i, "r"] = 255
                df.loc[i, "g"] = 255
                df.loc[i, "b"] = 255
                df.loc[i, "color_hex"] = "#ffffff"

    df.to_csv(output_csv, index=False)

    print(f"v8 轨迹生成完成！共 {len(df)} 个点 -> {output_csv}")
    print("   已正确处理嵌套孔洞（黑色区域内的白色空白不再被填充）")
    print("   所有画线 = 纯黑 #000000，抬笔移动 = 纯白 #ffffff")
    print(f"   填充模式: {fill_mode} (outline_first={outline_first})")
    if outline_first:
        inset_px = max(1, int(fill_inset_px if fill_inset_px is not None else line_spacing))
        print(f"   填充内缩: {inset_px} px (约 {inset_px * mm_per_pixel_y:.3f} mm，相对轮廓向内)")
    print(f"   方向折返统计(点积<0): {reversals}")
    print(f"   物理映射: {mm_per_pixel_x:.4f} mm/px (X), {mm_per_pixel_y:.4f} mm/px (Y)")
    print(f"   图像物理尺寸: {width * mm_per_pixel_x:.2f} mm x {height * mm_per_pixel_y:.2f} mm")
    print(f"   填充线间距: {line_spacing} px (约 {line_spacing * mm_per_pixel_y:.3f} mm)")
    print(f"   笔尖直径: {pen_diameter_mm:.3f} mm")

    if export_gif:
        print("⏳ 正在导出 GIF ...")
        cmd = [
            sys.executable,
            "visualize_trajectory_colored.py",
            output_csv,
            "--save", gif_path,
            "--linewidth", str(gif_linewidth),
            "--point-size", str(gif_point_size),
            "--fps", str(gif_fps),
            "--step", str(gif_step),
            "--no-show",
        ]
        subprocess.run(cmd, check=True)

    # debug 可视化
    if debug:
        overlay = color_img.copy()
        for path, is_travel in paths:
            pts = np.array([[int(p[0]), int(p[1])] for p in path], np.int32)
            line_color = (255, 0, 0) if is_travel else (0, 255, 0)
            cv2.polylines(overlay, [pts], False, line_color, thickness=2)
        cv2.imwrite(debug_overlay_path, cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
        print(f"已保存 {debug_overlay_path}（绿色=绘制，红色=抬笔）")

    return df


def generate_multi_color_trajectories(
    image_path: str,
    palette_colors,
    fill_mode: str = "concentric",
    outline_first: bool = None,
    color_tolerance: int = 0,
    line_spacing: int = None,
    scale: float = 0.001,
    output_csv: str = "trajectory_multi_color.csv",
    per_layer_dir: str = None,
    min_area: int = 50,
    pen_diameter_mm: float = 0.5,
    target_width_mm: float = None,
    target_height_mm: float = None,
    keep_aspect: bool = True,
    skip_empty_layers: bool = True,
    fill_inset_px: int = None,
    debug: bool = True,
):
    """按固定调色板将图拆成多个颜色图层，每层独立生成涂刷轨迹后合并 CSV。

    palette_colors: 如 ["#ff0000", "#00ff00", ...] 或 [(255,0,0), ...]，最多常用 5 色。
    绘制点 color_hex 为对应图层颜色；图层间切换与段间空走均为白色 #ffffff。
    """
    color_img = cv2.imread(image_path)
    if color_img is None:
        raise FileNotFoundError(f"无法读取图片: {image_path}")
    color_img = cv2.cvtColor(color_img, cv2.COLOR_BGR2RGB)
    height, width = color_img.shape[:2]

    scale_x_m = scale
    scale_y_m = scale
    if target_width_mm is not None and target_height_mm is not None:
        sx = (target_width_mm / width) / 1000.0
        sy = (target_height_mm / height) / 1000.0
        if keep_aspect:
            s = min(sx, sy)
            scale_x_m = scale_y_m = s
        else:
            scale_x_m, scale_y_m = sx, sy
    elif target_width_mm is not None:
        s = (target_width_mm / width) / 1000.0
        scale_x_m = scale_y_m = s
    elif target_height_mm is not None:
        s = (target_height_mm / height) / 1000.0
        scale_x_m = scale_y_m = s

    mm_per_pixel_y = scale_y_m * 1000.0
    if line_spacing is None:
        line_spacing = max(1, int(round(pen_diameter_mm / mm_per_pixel_y)))
    else:
        line_spacing = max(1, int(line_spacing))

    fill_mode = fill_mode.lower()
    if outline_first is None:
        outline_first = fill_mode in ("zigzag", "monotonic")

    palette = [_parse_color(c) for c in palette_colors]
    all_dfs = []
    layer_stats = []

    for idx, rgb in enumerate(palette):
        layer_name = _rgb_to_hex(*rgb)
        binary = _mask_for_color(color_img, rgb, tolerance=color_tolerance)
        if skip_empty_layers and cv2.countNonZero(binary) == 0:
            if debug:
                print(f"  图层 {idx + 1} {layer_name}: 无像素，跳过")
            continue

        binary = _preprocess_binary_mask(binary)
        paths, valid_contours = _generate_paths_from_binary(
            binary,
            height,
            width,
            line_spacing,
            min_area,
            fill_mode,
            outline_first,
            fill_inset_px=fill_inset_px,
        )
        if not any(not is_travel for _, is_travel in paths):
            if debug:
                print(f"  图层 {idx + 1} {layer_name}: 无有效路径，跳过")
            continue

        df_layer = _paths_to_dataframe(
            paths, scale_x_m, scale_y_m, draw_rgb=rgb, layer_name=layer_name
        )
        reversals = _count_direction_reversals(paths)
        layer_stats.append((layer_name, len(df_layer), reversals, len(valid_contours)))
        all_dfs.append(df_layer)

        if per_layer_dir:
            import os
            os.makedirs(per_layer_dir, exist_ok=True)
            safe = layer_name.lstrip("#")
            layer_csv = os.path.join(per_layer_dir, f"trajectory_{safe}.csv")
            df_layer.to_csv(layer_csv, index=False)
            if debug:
                print(f"  图层 CSV: {layer_csv}")

        if debug:
            overlay = color_img.copy()
            for path, is_travel in paths:
                pts = np.array([[int(p[0]), int(p[1])] for p in path], np.int32)
                c = (255, 0, 0) if is_travel else rgb[::-1]  # BGR for cv2
                cv2.polylines(overlay, [pts], False, c, thickness=2)
            safe = layer_name.lstrip("#")
            cv2.imwrite(
                f"debug_overlay_layer_{safe}.png",
                cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR),
            )

    if not all_dfs:
        raise ValueError("调色板中没有任何图层在图像中出现，请检查 palette 与 color_tolerance")

    df = pd.concat(all_dfs, ignore_index=True)
    df.to_csv(output_csv, index=False)

    print(f"多色轨迹完成 -> {output_csv}，共 {len(df)} 点，{len(all_dfs)} 个图层")
    print(f"   填充模式: {fill_mode} (outline_first={outline_first})")
    for name, npts, rev, ncnt in layer_stats:
        print(f"   {name}: {npts} 点, 折返={rev}, 轮廓数={ncnt}")

    return df


# ====================== 使用示例 ======================
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="图像 -> 涂刷轨迹 CSV")
    parser.add_argument("image", nargs="?", default="test_picture.jpg")
    parser.add_argument(
        "--fill-mode",
        choices=("zigzag", "monotonic", "concentric"),
        default="concentric",
        help="zigzag=之字形; monotonic=单向平行线; concentric=同心环",
    )
    parser.add_argument(
        "--palette",
        nargs="+",
        default=None,
        help='多色分层，如 --palette "#ff0000" "#00ff00" "#0000ff"',
    )
    parser.add_argument(
        "--color-tolerance",
        type=int,
        default=0,
        help="多色匹配容差 0=精确匹配",
    )
    parser.add_argument(
        "--per-layer-dir",
        default=None,
        help="额外为每个颜色图层输出单独 CSV 的目录",
    )
    parser.add_argument(
        "--outline-first",
        action="store_true",
        help="先描轮廓再填充(默认 zigzag/monotonic 开启，concentric 关闭)",
    )
    parser.add_argument(
        "--fill-inset-px",
        type=int,
        default=None,
        help="先描边时填充区内缩像素，默认等于一笔径(line_spacing)",
    )
    parser.add_argument("--output", default=None, help="输出 CSV 路径")
    parser.add_argument(
        "--compare",
        action="store_true",
        help="同时生成 zigzag / monotonic / concentric 对比",
    )
    parser.add_argument("--export-gif", action="store_true")
    args = parser.parse_args()

    common = dict(
        binary_img_path=args.image,
        line_spacing=None,
        scale=0.001,
        pen_diameter_mm=0.5,
        target_width_mm=100.0,
        target_height_mm=100.0,
        keep_aspect=True,
        export_gif=args.export_gif,
        gif_step=50,
        travel_threshold=12.0,
        debug=True,
    )

    if args.palette:
        generate_multi_color_trajectories(
            image_path=args.image,
            palette_colors=args.palette,
            fill_mode=args.fill_mode,
            outline_first=args.outline_first if args.outline_first else None,
            color_tolerance=args.color_tolerance,
            output_csv=args.output or "trajectory_multi_color.csv",
            per_layer_dir=args.per_layer_dir,
            pen_diameter_mm=common["pen_diameter_mm"],
            target_width_mm=common["target_width_mm"],
            target_height_mm=common["target_height_mm"],
            keep_aspect=common["keep_aspect"],
            scale=common["scale"],
            line_spacing=None,
            fill_inset_px=args.fill_inset_px,
            debug=common["debug"],
        )
    elif args.compare:
        for mode in ("zigzag", "monotonic", "concentric"):
            generate_fill_trajectories_v8(
                **common,
                fill_mode=mode,
                outline_first=(mode in ("zigzag", "monotonic")),
                fill_inset_px=args.fill_inset_px,
                output_csv=f"trajectory_{mode}.csv",
                debug_overlay_path=f"debug_overlay_{mode}.png",
            )
    else:
        out = args.output or (
            "trajectory_colored_v14.csv"
            if args.fill_mode == "zigzag"
            else "trajectory_concentric.csv"
        )
        df = generate_fill_trajectories_v8(
            **common,
            fill_mode=args.fill_mode,
            outline_first=args.outline_first if args.outline_first else None,
            fill_inset_px=args.fill_inset_px,
            output_csv=out,
        )
        print(df.head(20))