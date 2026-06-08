#!/usr/bin/env python3
"""Animate trajectory from CSV - 优化版"""

import argparse
import csv
import os
import sys

# 必须在 import matplotlib 之前执行，避免 ~/.local 的 NumPy 2.x 与系统 matplotlib 冲突
sys.path = [
    path for path in sys.path
    if '/home/oscar/.local/lib/python3.10/site-packages' not in path
]
os.environ.setdefault('MPLCONFIGDIR', '/tmp/matplotlib-cache')

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.collections import LineCollection


def _normalize_row(row):
    return {key.strip().lstrip('\ufeff'): value for key, value in row.items()}


def _color_from_row(row):
    if 'color_hex' in row and row['color_hex'].strip():
        return row['color_hex'].strip()

    if all(key in row for key in ('r', 'g', 'b')):
        r = int(float(row['r']))
        g = int(float(row['g']))
        b = int(float(row['b']))
        return f'#{r:02x}{g:02x}{b:02x}'

    return None


def read_colored_trajectory(filename):
    records = []
    with open(filename, newline='') as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames or []
        normalized_fields = [name.strip().lstrip('\ufeff') for name in fieldnames]

        if 'x' not in normalized_fields or 'y' not in normalized_fields:
            raise ValueError(f'{filename} 缺少 x/y 列，当前列: {normalized_fields}')

        has_color = (
            'color_hex' in normalized_fields
            or all(name in normalized_fields for name in ('r', 'g', 'b'))
        )
        if not has_color:
            raise ValueError(
                f'{filename} 缺少颜色列。请使用 trajectory_colored.csv，'
                f'或先运行 image_to_trajectory.py 生成带 color_hex 的文件。'
                f'当前列: {normalized_fields}'
            )

        for idx, row in enumerate(reader, start=2):
            row = _normalize_row(row)
            color = _color_from_row(row)
            if color is None:
                raise ValueError(f'{filename} 第 {idx} 行颜色无效，需包含 color_hex 或 r/g/b。')
            records.append((
                float(row['time']),
                float(row['x']),
                float(row['y']),
                color,
            ))

    records.sort(key=lambda item: item[0])
    times = [item[0] for item in records]
    x = [item[1] for item in records]
    y = [item[2] for item in records]
    colors = [item[3] for item in records]
    return times, x, y, colors


def build_all_segments(x, y, colors):
    points = list(zip(x, y))
    segments = []
    segment_colors = []
    for i in range(len(points) - 1):
        segments.append([points[i], points[i + 1]])
        segment_colors.append(colors[i])
    return segments, segment_colors


def setup_axes(x, y):
    margin = 0.02
    fig, ax = plt.subplots(figsize=(12, 10), facecolor='white')
    ax.set_facecolor('white')
    ax.set_xlim(min(x) - margin, max(x) + margin)
    ax.set_ylim(max(y) + margin, min(y) - margin)
    ax.set_aspect('equal', adjustable='box')
    ax.set_xlabel('X', color='black', fontsize=12)
    ax.set_ylabel('Y', color='black', fontsize=12)
    ax.set_title('Trajectory Animation (colored by image)', color='black', fontsize=14)
    ax.tick_params(colors='black')
    for spine in ax.spines.values():
        spine.set_color('black')
    ax.grid(True, alpha=0.2, color='gray')
    return fig, ax


def animate_trajectory(
    x,
    y,
    colors,
    linewidth=4.0,
    fps=30,
    step=8,
    point_size=20.0,
    save_path=None,
    show=True,
):
    segments, segment_colors = build_all_segments(x, y, colors)
    if not segments:
        print('至少需要2个点才能绘制')
        sys.exit(1)
    points = list(zip(x, y))

    frame_indices = list(range(step, len(segments) + 1, step))
    if frame_indices[-1] != len(segments):
        frame_indices.append(len(segments))

    fig, ax = setup_axes(x, y)

    lc = LineCollection([], colors=[], linewidths=linewidth,
                        capstyle='round', joinstyle='round', zorder=2)
    ax.add_collection(lc)
    points_plot = ax.scatter([], [], s=point_size, c=[], marker='o', zorder=3)

    head = ax.scatter([], [], s=150, color='yellow', edgecolors='black',
                      linewidths=2, zorder=5, label='Current')
    start = ax.scatter([x[0]], [y[0]], color='lime', s=100,
                       edgecolors='black', linewidths=1.5, zorder=4, label='Start')

    ax.legend(loc='upper right', facecolor='white', edgecolor='black', labelcolor='black')

    progress_text = ax.text(0.02, 0.98, '', transform=ax.transAxes,
                            color='black', fontsize=12, va='top', ha='left')

    def update(frame_idx):
        end = frame_indices[frame_idx]
        visible = segments[:end]
        lc.set_segments(visible)
        lc.set_color(segment_colors[:end])
        visible_points = points[:end + 1]
        points_plot.set_offsets(visible_points)
        points_plot.set_color(colors[:end + 1])
        head.set_offsets([visible_points[-1]])
        progress = end / len(segments) * 100
        progress_text.set_text(f'Segments: {end}/{len(segments)} ({progress:.1f}%)')
        return lc, points_plot, head, progress_text

    plt.tight_layout()

    if save_path:
        save_anim = FuncAnimation(fig, update, frames=len(frame_indices),
                                  interval=max(1, int(1000/fps)), blit=False, repeat=False)
        writer = PillowWriter(fps=fps)
        save_anim.save(save_path, writer=writer, dpi=120)
        print(f'✅ GIF 已保存: {save_path}')

    if show:
        anim = FuncAnimation(fig, update, frames=len(frame_indices),
                             interval=max(1, int(1000/fps)), blit=False, repeat=True)
        plt.show()
        return anim

    plt.close(fig)
    return None


def _hex_to_rgb(hex_color):
    """将 16 进制颜色转换为 RGB 元组"""
    hex_color = hex_color.lstrip('#')
    return tuple(int(hex_color[i:i+2], 16) for i in (0, 2, 4))


def _is_black(color_hex, threshold=128):
    """判断颜色是否为黑色（RGB值都小于阈值）"""
    r, g, b = _hex_to_rgb(color_hex)
    return (r + g + b) / 3 < threshold


def trajectory_to_gcode(
    csv_path,
    output_path='trajectory07.gcode',
    pen_down_z=10,
    pen_up_z=20,
    feed_rate=500,
    color_threshold=128,
    scale_x=1.0,
    scale_y=1.0,
    offset_x=0,
    offset_y=0,
):
    """
    将轨迹 CSV 转换为 G-code
    
    参数:
        csv_path: 轨迹 CSV 文件路径
        output_path: 输出 G-code 文件路径
        pen_down_z: 笔落下时的 Z 轴高度
        pen_up_z: 笔抬起时的 Z 轴高度
        feed_rate: 进给速率 (mm/min)
        color_threshold: 黑色颜色阈值（RGB均值 < 此值为黑色）
        scale_x: X 轴缩放系数
        scale_y: Y 轴缩放系数
        offset_x: X 轴偏移
        offset_y: Y 轴偏移
    """
    _, x, y, colors = read_colored_trajectory(csv_path)
    
    # CSV 中的坐标单位是米，转换为毫米（G-code 标准）
    x = [val * 1000.0 for val in x]
    y = [val * 1000.0 for val in y]
    
    # 缩放和偏移坐标
    x_scaled = [val * scale_x + offset_x for val in x]
    y_scaled = [val * scale_y + offset_y for val in y]
    
    gcode_lines = []
    
    # G-code header
    gcode_lines.append('; G-code trajectory file')
    gcode_lines.append('; Auto-generated from trajectory CSV')
    gcode_lines.append('; Units: mm')
    gcode_lines.append('G28                    ; Home')
    gcode_lines.append(f'G1 Z{pen_up_z} F200   ; Initial pen up')
    gcode_lines.append('')
    
    current_pen_down = False
    
    for i in range(len(x_scaled)):
        current_color = colors[i]
        is_black = _is_black(current_color, color_threshold)
        
        # Check if pen state needs to change
        if is_black and not current_pen_down:
            # Pen up -> pen down
            gcode_lines.append(f'G1 X{x_scaled[i]:.2f} Y{y_scaled[i]:.2f} Z{pen_up_z} F{feed_rate}  ; Move to point {i}')
            gcode_lines.append(f'G1 Z{pen_down_z} F200  ; Pen down')
            current_pen_down = True
        elif not is_black and current_pen_down:
            # Pen down -> pen up
            gcode_lines.append(f'G1 Z{pen_up_z} F200  ; Pen up')
            gcode_lines.append(f'G1 X{x_scaled[i]:.2f} Y{y_scaled[i]:.2f} F{feed_rate}  ; Move to point {i}')
            current_pen_down = False
        else:
            # Pen state unchanged, just move
            z_coord = pen_down_z if is_black else pen_up_z
            gcode_lines.append(f'G1 X{x_scaled[i]:.2f} Y{y_scaled[i]:.2f} Z{z_coord} F{feed_rate}  ; Point {i}')
    
    # G-code footer
    gcode_lines.append('')
    gcode_lines.append(f'G1 Z{pen_up_z} F200   ; Final pen up')
    gcode_lines.append('G28                    ; Home')
    gcode_lines.append('M30                    ; End of program')
    
    # Write to file with UTF-8 encoding
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(gcode_lines))
    
    print(f'✅ G-code 已保存: {output_path}')
    print(f'   总点数: {len(x_scaled)}')
    print(f'   笔落下 Z: {pen_down_z}, 笔抬起 Z: {pen_up_z}')
    print(f'   进给速率: {feed_rate} mm/min')


def export_gif_from_csv(
    csv_path,
    save_path='trajectory_anim.gif',
    linewidth=4.0,
    fps=30,
    step=8,
    point_size=20.0,
):
    _, x, y, colors = read_colored_trajectory(csv_path)
    animate_trajectory(
        x,
        y,
        colors,
        linewidth=linewidth,
        fps=fps,
        step=step,
        point_size=point_size,
        save_path=save_path,
        show=False,
    )


def main():
    parser = argparse.ArgumentParser(description='优化版轨迹动画和 G-code 导出')
    parser.add_argument('csv_path', nargs='?', default='trajectory_concentric.csv')
    parser.add_argument('--save', help='保存为GIF，例如 trajectory.gif')
    parser.add_argument('--gcode', help='导出为 G-code，例如 trajectory.gcode')
    parser.add_argument('--linewidth', type=float, default=4.0)
    parser.add_argument('--point-size', type=float, default=20.0, help='动态点大小')
    parser.add_argument('--fps', type=int, default=30)
    parser.add_argument('--step', type=int, default=8, help='越大动画越快')
    parser.add_argument('--no-show', action='store_true', help='只导出，不弹出窗口')
    parser.add_argument('--pen-down-z', type=float, default=10, help='笔落下时的 Z 轴高度')
    parser.add_argument('--pen-up-z', type=float, default=20, help='笔抬起时的 Z 轴高度')
    parser.add_argument('--feed-rate', type=float, default=500, help='进给速率 (mm/min)')
    parser.add_argument('--color-threshold', type=int, default=128, help='黑色判断阈值 (0-255)')
    parser.add_argument('--scale-x', type=float, default=1.0, help='X 轴缩放系数')
    parser.add_argument('--scale-y', type=float, default=1.0, help='Y 轴缩放系数')
    parser.add_argument('--offset-x', type=float, default=0, help='X 轴偏移')
    parser.add_argument('--offset-y', type=float, default=0, help='Y 轴偏移')
    args = parser.parse_args()

    _, x, y, colors = read_colored_trajectory(args.csv_path)
    print(f'✅ 加载 {len(x)} 个点，{len(x)-1} 段线段')

    # 导出 GIF
    if args.save:
        animate_trajectory(
            x,
            y,
            colors,
            linewidth=args.linewidth,
            fps=args.fps,
            step=args.step,
            point_size=args.point_size,
            save_path=args.save,
            show=False,
        )

    # 导出 G-code
    if args.gcode:
        trajectory_to_gcode(
            args.csv_path,
            output_path=args.gcode,
            pen_down_z=args.pen_down_z,
            pen_up_z=args.pen_up_z,
            feed_rate=args.feed_rate,
            color_threshold=args.color_threshold,
            scale_x=args.scale_x,
            scale_y=args.scale_y,
            offset_x=args.offset_x,
            offset_y=args.offset_y,
        )

    # 显示动画（如果没有 --gcode 且没有 --save，或未指定 --no-show）
    if not args.gcode and not args.save and not args.no_show:
        animate_trajectory(
            x,
            y,
            colors,
            linewidth=args.linewidth,
            fps=args.fps,
            step=args.step,
            point_size=args.point_size,
            save_path=None,
            show=True,
        )

if __name__ == '__main__':
    main()