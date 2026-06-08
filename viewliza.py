import csv
import os
import sys

# Keep pip user packages such as ~/.local NumPy 2.x out of this script.
# The Ubuntu matplotlib package here expects the system NumPy 1.x ABI.
sys.path = [
    path for path in sys.path
    if '/home/oscar/.local/lib/python3.10/site-packages' not in path
]
os.environ.setdefault('MPLCONFIGDIR', '/tmp/matplotlib-cache')

import matplotlib.pyplot as plt

def read_trajectory(filename):
    data = {'time': [], 'x': [], 'y': [], 'z': [], 'vx': [], 'vy': [], 'vz': []}
    with open(filename, newline='') as f:
        reader = csv.DictReader(f)
        for row in reader:
            data['time'].append(float(row['time']))
            data['x'].append(float(row['x']))
            data['y'].append(float(row['y']))
            data['z'].append(float(row.get('z') or 0.0))

            for key in ('vx', 'vy', 'vz'):
                value = row.get(key)
                data[key].append(float(value) if value not in (None, '') else None)
    return data

def remove_duplicate_times(data):
    unique = {k: [] for k in data}
    prev_t = None
    for i in range(len(data['time'])):
        t = data['time'][i]
        if prev_t is None or abs(t - prev_t) > 1e-9:
            for k in data:
                unique[k].append(data[k][i])
            prev_t = t
    return unique

def gradient(values, times):
    count = len(values)
    if count < 2:
        return [0.0] * count

    result = []
    for i in range(count):
        if i == 0:
            dv = values[1] - values[0]
            dt = times[1] - times[0]
        elif i == count - 1:
            dv = values[-1] - values[-2]
            dt = times[-1] - times[-2]
        else:
            dv = values[i + 1] - values[i - 1]
            dt = times[i + 1] - times[i - 1]

        result.append(dv / dt if abs(dt) > 1e-12 else 0.0)

    return result

# ================== 读取数据 ==================
raw = read_trajectory('trajectory_filled.csv')
data = remove_duplicate_times(raw)

if any(value is None for value in data['vx']):
    data['vx'] = gradient(data['x'], data['time'])
if any(value is None for value in data['vy']):
    data['vy'] = gradient(data['y'], data['time'])
if any(value is None for value in data['vz']):
    data['vz'] = gradient(data['z'], data['time'])

speed = [(vx**2 + vy**2 + vz**2)**0.5 for vx,vy,vz in zip(data['vx'], data['vy'], data['vz'])]

# 计算加速度（因为 CSV 中 ax=0）
ax_vals = gradient(data['vx'], data['time'])
ay_vals = gradient(data['vy'], data['time'])
az_vals = gradient(data['vz'], data['time'])
a_mag = [(ax**2 + ay**2 + az**2)**0.5 for ax,ay,az in zip(ax_vals, ay_vals, az_vals)]

# ================== 绘图（只保留 3 个主要子图） ==================
fig = plt.figure(figsize=(16, 9))

# 1. 3D 轨迹
ax1 = fig.add_subplot(131, projection='3d')

# 主体散点（按速度着色）
sc = ax1.scatter(data['x'], data['y'], data['z'], c=speed, cmap='viridis', s=10, alpha=0.8)

# 主体轨迹线
ax1.plot(data['x'], data['y'], data['z'], 'k-', linewidth=1.2, alpha=0.7)

# 【新增】起点（红色，大一点）
ax1.scatter([data['x'][0]], [data['y'][0]], [data['z'][0]], 
            color='red', s=120, marker='o', edgecolors='black', linewidth=1.5, label='Start Point')

# 【新增】终点（绿色，大一点）
ax1.scatter([data['x'][-1]], [data['y'][-1]], [data['z'][-1]], 
            color='green', s=120, marker='o', edgecolors='black', linewidth=1.5, label='End Point')

ax1.set_title('3D Trajectory (colored by Speed)')
ax1.set_xlabel('X (mm)')
ax1.set_ylabel('Y (mm)')
ax1.set_zlabel('Z (mm)')

# 颜色条
plt.colorbar(sc, ax=ax1, label='Speed (mm/s)', shrink=0.6)

# 图例（显示起点和终点）
ax1.legend(loc='upper left', fontsize=10)

# 2. 速度分量（vx, vy, vz 全部显示）
ax2 = fig.add_subplot(132)
ax2.plot(data['time'], data['vx'], label='Vx', linewidth=2)
ax2.plot(data['time'], data['vy'], label='Vy', linewidth=2)
ax2.plot(data['time'], data['vz'], label='Vz', linewidth=2)
ax2.plot(data['time'], speed, label='Speed', linewidth=3, color='orange')
ax2.set_title('Velocity Components')
ax2.set_xlabel('Time (s)')
ax2.set_ylabel('Velocity (mm/s)')
ax2.legend()
ax2.grid(True)

# 3. 加速度分量
ax3 = fig.add_subplot(133)
ax3.plot(data['time'], ax_vals, label='Ax', linewidth=2)
ax3.plot(data['time'], ay_vals, label='Ay', linewidth=2)
ax3.plot(data['time'], az_vals, label='Az', linewidth=2)
ax3.plot(data['time'], a_mag, label='|A|', linewidth=3, color='red')
ax3.set_title('Acceleration Components (from velocity)')
ax3.set_xlabel('Time (s)')
ax3.set_ylabel('Acceleration (mm/s²)')
ax3.legend()
ax3.grid(True)

plt.tight_layout()
plt.show()
