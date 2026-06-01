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
    parser = argparse.ArgumentParser(description='优化版轨迹动画')
    parser.add_argument('csv_path', nargs='?', default='trajectory_colored_v8.csv')
    parser.add_argument('--save', help='保存为GIF，例如 trajectory.gif')
    parser.add_argument('--linewidth', type=float, default=4.0)
    parser.add_argument('--point-size', type=float, default=20.0, help='动态点大小')
    parser.add_argument('--fps', type=int, default=30)
    parser.add_argument('--step', type=int, default=8, help='越大动画越快')
    parser.add_argument('--no-show', action='store_true', help='只导出，不弹出窗口')
    args = parser.parse_args()

    _, x, y, colors = read_colored_trajectory(args.csv_path)
    print(f'加载 {len(x)} 个点，{len(x)-1} 段线段')

    animate_trajectory(
        x,
        y,
        colors,
        linewidth=args.linewidth,
        fps=args.fps,
        step=args.step,
        point_size=args.point_size,
        save_path=args.save,
        show=not args.no_show,
    )

if __name__ == '__main__':
    main()