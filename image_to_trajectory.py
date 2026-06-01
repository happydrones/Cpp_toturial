import cv2
import numpy as np
import pandas as pd
import subprocess
import sys

def generate_fill_trajectories_v8(
    binary_img_path: str,
    line_spacing: int = None,
    scale: float = 0.001,
    output_csv: str = "trajectory_colored_v8.csv",
    min_area: int = 50,
    travel_threshold: float = 12.0,      # 兼容参数：v8.1 开始优先使用显式抬笔段标记
    pen_diameter_mm: float = 0.5,
    target_width_mm: float = None,
    target_height_mm: float = None,
    keep_aspect: bool = True,
    export_gif: bool = False,
    gif_path: str = "trajectory_anim.gif",
    gif_linewidth: float = 1.0,
    gif_point_size: float = 4.0,
    gif_fps: int = 30,
    gif_step: int = 3,
    debug: bool = True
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

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=1)
    binary = cv2.dilate(binary, kernel, iterations=1)

    # 2. 提取所有轮廓（关键修改：使用 RETR_TREE 支持嵌套孔洞）
    contours, hierarchy = cv2.findContours(
        binary, cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE
    )

    # 过滤太小的轮廓
    valid_contours = [cnt for cnt in contours if cv2.contourArea(cnt) > min_area]

    if debug:
        cv2.imwrite("debug_binary_clean.png", binary.astype(np.uint8) * 255)
        print(f"✅ 找到 {len(valid_contours)} 个轮廓（已包含内外嵌套孔洞）")

    # 3. 生成轨迹（轮廓 + 水平填充）
    # paths: List[Tuple[List[(x, y)], is_travel]]
    # is_travel=True 表示抬笔移动，不绘制黑线
    paths = []
    last_end = None

    # 先画所有轮廓（外轮廓 + 内孔轮廓全部画黑线）
    for cnt in valid_contours:
        contour_points = [(float(p[0][0]), float(p[0][1])) for p in cnt]
        contour_points.append(contour_points[0])   # 闭合

        if last_end is not None:
            paths.append(([last_end, contour_points[0]], True))   # 图形间抬笔
        paths.append((contour_points, False))
        last_end = contour_points[-1]

    # 水平填充（全局扫描，自动避开白色孔洞）
    for line_idx, y in enumerate(range(0, height, line_spacing)):
        segments = []
        x = 0
        while x < width:
            if binary[y, x]:
                start_x = x
                while x < width and binary[y, x]:
                    x += 1
                end_x = x
                segments.append((start_x, end_x))
            else:
                x += 1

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

            if last_end is not None:
                paths.append(([last_end, seg_points[0]], True))
            paths.append((seg_points, False))
            last_end = seg_points[1]

    # 4. 转为 DataFrame（只有黑白两种颜色）
    points = []
    t = 0.0
    for path, is_travel in paths:
        color = "#ffffff" if is_travel else "#000000"
        r, g, b = (255, 255, 255) if is_travel else (0, 0, 0)
        for (px, py) in path:
            world_x = px * scale_x_m
            world_y = py * scale_y_m
            points.append({
                "time": t,
                "x": world_x,
                "y": world_y,
                "r": r, "g": g, "b": b,
                "color_hex": color
            })
            t += 0.01

    df = pd.DataFrame(points)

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

    print(f"✅ v8 轨迹生成完成！共 {len(df)} 个点 → {output_csv}")
    print("   已正确处理嵌套孔洞（黑色区域内的白色空白不再被填充）")
    print("   所有画线 = 纯黑 #000000，抬笔移动 = 纯白 #ffffff")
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
        cv2.imwrite("debug_trajectory_overlay.png", cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
        print("✅ 已保存 debug_trajectory_overlay.png（绿色=绘制，蓝色=抬笔）")

    return df


# ====================== 使用示例 ======================
if __name__ == "__main__":
    df = generate_fill_trajectories_v8(
        binary_img_path="test_picture.jpg",   # 你的原图
        line_spacing=None,                    # None=按 pen_diameter_mm 自动计算
        scale=0.001,                          # 兼容旧逻辑（米/像素）
        pen_diameter_mm=0.5,                  # 你的笔尖直径
        target_width_mm=200.0,                # 建议指定目标宽或目标高（mm）
        target_height_mm=None,                # 与 target_width_mm 二选一即可
        export_gif=True,                      # 运行规划时同步导出 GIF
        gif_path="trajectory_anim.gif",
        gif_linewidth=1.0,
        gif_point_size=4.0,
        gif_fps=30,
        gif_step=3,
        travel_threshold=12.0,                # 抬笔距离，可微调
        debug=True
    )
    print(df.head(20))