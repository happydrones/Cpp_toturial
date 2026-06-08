from dataclasses import dataclass
from typing import List, Tuple, Dict, Any
import math


Point = Tuple[float, float]
PathItem = Tuple[List[Point], bool]


@dataclass
class PlannerConfig:
    # 速度单位 mm/s，加速度单位 mm/s^2
    vmax_draw_mm_s: float = 40.0
    vmax_travel_mm_s: float = 120.0
    amax_xy_mm_s2: float = 800.0
    junction_deviation_mm: float = 0.02
    dt_s: float = 0.01
    min_segment_mm: float = 1e-6


@dataclass
class MotionBlock:
    x0_m: float
    y0_m: float
    x1_m: float
    y1_m: float
    length_mm: float
    ux: float
    uy: float
    is_travel: bool
    vmax_mm_s: float
    color_hex: str


def _junction_speed_limit_mm_s(
    prev_block: MotionBlock,
    next_block: MotionBlock,
    config: PlannerConfig,
) -> float:
    # 抬笔和落笔的边界处采用更保守策略，降低突变
    if prev_block.is_travel != next_block.is_travel:
        return 0.0

    dot = prev_block.ux * next_block.ux + prev_block.uy * next_block.uy
    dot = max(-1.0, min(1.0, dot))

    if dot > 0.999999:
        return min(prev_block.vmax_mm_s, next_block.vmax_mm_s)
    if dot < -0.999999:
        return 0.0

    # 参考 Marlin/GRBL 常见的 junction deviation 约束形式
    sin_theta_over_2 = math.sqrt(0.5 * (1.0 - dot))
    if sin_theta_over_2 >= 1.0:
        return 0.0
    if sin_theta_over_2 <= 1e-9:
        return min(prev_block.vmax_mm_s, next_block.vmax_mm_s)

    v = math.sqrt(
        config.amax_xy_mm_s2
        * config.junction_deviation_mm
        * sin_theta_over_2
        / (1.0 - sin_theta_over_2)
    )
    return min(v, prev_block.vmax_mm_s, next_block.vmax_mm_s)


def _build_motion_blocks(paths_world: List[PathItem], config: PlannerConfig) -> List[MotionBlock]:
    blocks: List[MotionBlock] = []
    for path, is_travel in paths_world:
        if len(path) < 2:
            continue
        vmax = config.vmax_travel_mm_s if is_travel else config.vmax_draw_mm_s
        color = "#ffffff" if is_travel else "#000000"
        for i in range(len(path) - 1):
            x0, y0 = path[i]
            x1, y1 = path[i + 1]
            dx_m = x1 - x0
            dy_m = y1 - y0
            length_m = math.hypot(dx_m, dy_m)
            length_mm = length_m * 1000.0
            if length_mm < config.min_segment_mm:
                continue
            inv_len = 1.0 / length_m
            blocks.append(
                MotionBlock(
                    x0_m=x0,
                    y0_m=y0,
                    x1_m=x1,
                    y1_m=y1,
                    length_mm=length_mm,
                    ux=dx_m * inv_len,
                    uy=dy_m * inv_len,
                    is_travel=is_travel,
                    vmax_mm_s=vmax,
                    color_hex=color,
                )
            )
    return blocks


def _plan_vertex_speeds(blocks: List[MotionBlock], config: PlannerConfig) -> List[float]:
    n = len(blocks)
    if n == 0:
        return []

    # 顶点速度：大小为 n+1，第 i 个表示 block i 的入口速度
    vertex_v = [0.0] * (n + 1)
    vertex_v[0] = 0.0
    vertex_v[-1] = 0.0

    for i in range(1, n):
        vertex_v[i] = _junction_speed_limit_mm_s(blocks[i - 1], blocks[i], config)

    # 前向约束：受加速度与段长限制
    for i in range(n):
        a = config.amax_xy_mm_s2
        max_exit = math.sqrt(max(0.0, vertex_v[i] ** 2 + 2.0 * a * blocks[i].length_mm))
        vertex_v[i + 1] = min(vertex_v[i + 1], max_exit, blocks[i].vmax_mm_s)

    # 后向约束：保证可在后续距离内减速
    for i in range(n - 1, -1, -1):
        a = config.amax_xy_mm_s2
        max_entry = math.sqrt(max(0.0, vertex_v[i + 1] ** 2 + 2.0 * a * blocks[i].length_mm))
        vertex_v[i] = min(vertex_v[i], max_entry, blocks[i].vmax_mm_s)

    # 再做一轮前向收敛，避免一次反向后破坏前向可达性
    for i in range(n):
        a = config.amax_xy_mm_s2
        max_exit = math.sqrt(max(0.0, vertex_v[i] ** 2 + 2.0 * a * blocks[i].length_mm))
        vertex_v[i + 1] = min(vertex_v[i + 1], max_exit, blocks[i].vmax_mm_s)

    return vertex_v


def _sample_block(
    block: MotionBlock,
    v0_mm_s: float,
    v1_mm_s: float,
    t_offset_s: float,
    config: PlannerConfig,
    include_start: bool,
) -> Tuple[List[Dict[str, Any]], float]:
    d = block.length_mm
    a = config.amax_xy_mm_s2
    v_limit = block.vmax_mm_s

    v_peak_sq = max(0.0, a * d + 0.5 * (v0_mm_s * v0_mm_s + v1_mm_s * v1_mm_s))
    v_peak = math.sqrt(v_peak_sq)
    v_peak = min(v_peak, v_limit)

    d_acc = max(0.0, (v_peak * v_peak - v0_mm_s * v0_mm_s) / (2.0 * a))
    d_dec = max(0.0, (v_peak * v_peak - v1_mm_s * v1_mm_s) / (2.0 * a))
    d_cruise = max(0.0, d - d_acc - d_dec)

    t_acc = max(0.0, (v_peak - v0_mm_s) / a)
    t_dec = max(0.0, (v_peak - v1_mm_s) / a)
    t_cruise = d_cruise / max(v_peak, 1e-9)
    t_total = max(0.0, t_acc + t_cruise + t_dec)

    rows: List[Dict[str, Any]] = []
    if t_total <= 1e-12:
        return rows, t_offset_s

    steps = max(1, int(math.floor(t_total / config.dt_s)))
    start_idx = 0 if include_start else 1

    for i in range(start_idx, steps + 1):
        t_local = i * t_total / steps

        if t_local <= t_acc:
            v_mm_s = v0_mm_s + a * t_local
            s_mm = v0_mm_s * t_local + 0.5 * a * t_local * t_local
            a_mm_s2 = a
        elif t_local <= (t_acc + t_cruise):
            tc = t_local - t_acc
            v_mm_s = v_peak
            s_mm = d_acc + v_peak * tc
            a_mm_s2 = 0.0
        else:
            td = t_local - (t_acc + t_cruise)
            v_mm_s = max(v1_mm_s, v_peak - a * td)
            s_mm = d_acc + d_cruise + v_peak * td - 0.5 * a * td * td
            a_mm_s2 = -a

        s_mm = min(max(0.0, s_mm), d)
        s_m = s_mm / 1000.0
        x_m = block.x0_m + block.ux * s_m
        y_m = block.y0_m + block.uy * s_m

        vx_m_s = block.ux * (v_mm_s / 1000.0)
        vy_m_s = block.uy * (v_mm_s / 1000.0)
        ax_m_s2 = block.ux * (a_mm_s2 / 1000.0)
        ay_m_s2 = block.uy * (a_mm_s2 / 1000.0)

        is_white = block.is_travel
        rows.append(
            {
                "time": t_offset_s + t_local,
                "x": x_m,
                "y": y_m,
                "vx": vx_m_s,
                "vy": vy_m_s,
                "ax": ax_m_s2,
                "ay": ay_m_s2,
                "is_travel": int(is_white),
                "r": 255 if is_white else 0,
                "g": 255 if is_white else 0,
                "b": 255 if is_white else 0,
                "color_hex": block.color_hex,
            }
        )

    return rows, t_offset_s + t_total


def plan_paths_with_marlin_kinematics(
    paths_world: List[PathItem],
    config: PlannerConfig = PlannerConfig(),
) -> List[Dict[str, Any]]:
    blocks = _build_motion_blocks(paths_world, config)
    if not blocks:
        return []

    vertex_v = _plan_vertex_speeds(blocks, config)
    rows: List[Dict[str, Any]] = []

    t_offset = 0.0
    for i, block in enumerate(blocks):
        include_start = (i == 0)
        block_rows, t_offset = _sample_block(
            block=block,
            v0_mm_s=vertex_v[i],
            v1_mm_s=vertex_v[i + 1],
            t_offset_s=t_offset,
            config=config,
            include_start=include_start,
        )
        rows.extend(block_rows)

    # 强制最后一个点收敛到终点、速度加速度归零，避免浮点累计误差
    if rows:
        rows[-1]["x"] = blocks[-1].x1_m
        rows[-1]["y"] = blocks[-1].y1_m
        rows[-1]["vx"] = 0.0
        rows[-1]["vy"] = 0.0
        rows[-1]["ax"] = 0.0
        rows[-1]["ay"] = 0.0

    return rows
