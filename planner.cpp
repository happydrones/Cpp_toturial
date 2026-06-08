#include <vector>
#include <cmath>
#include <iostream>
#include <fstream>

// ====================== 1. 基础结构体 ======================
struct Waypoint3D {
    double x, y, z;
};

struct TrajectoryPoint {
    double time;
    double x, y, z;
    double vx, vy, vz;
    double ax, ay, az;
};

// ====================== 2. Klipper 风格规划器（起点从0加速版） ======================
class KlipperStylePlanner {
public:
    double max_vel = 100.0;          // mm/s
    double max_acc = 1000.0;         // mm/s²
    double junction_deviation = 0.1; // mm

    std::vector<TrajectoryPoint> plan(const std::vector<Waypoint3D>& waypoints, double total_time = 10.0) {
        if (waypoints.size() < 2) return {};

        std::vector<TrajectoryPoint> trajectory;
        double current_time = 0.0;
        double dt = 0.01;

        // 计算 junction velocity（中间转折点）
        std::vector<double> junction_vels(waypoints.size(), max_vel);
        for (size_t i = 1; i < waypoints.size() - 1; ++i) {
            junction_vels[i] = calculateJunctionVelocity(waypoints[i-1], waypoints[i], waypoints[i+1]);
        }

        // 【关键修改】起点和终点强制从静止开始/结束
        junction_vels[0] = 0.0;
        if (!junction_vels.empty()) junction_vels.back() = 0.0;

        // 对每一段做规划
        for (size_t i = 0; i + 1 < waypoints.size(); ++i) {
            const auto& start = waypoints[i];
            const auto& end   = waypoints[i+1];

            double start_vel = junction_vels[i];
            double end_vel   = junction_vels[i+1];

            double segment_time = calculateTrapezoidTime(start, end, start_vel, end_vel);

            // 采样轨迹点（避免最后一段把终点重复加入）
            int steps = static_cast<int>(segment_time / dt) + 1;
            bool is_last_segment = (i + 1 == waypoints.size() - 1);

            for (int step = 0; step <= steps; ++step) {
                // 最后一段的最后一个点必须保留，其它段的终点跳过（防止时间重复）
                if (!is_last_segment && step == steps) continue;

                double ratio = static_cast<double>(step) / steps;
                TrajectoryPoint p;
                p.time = current_time + ratio * segment_time;

                p.x = start.x + ratio * (end.x - start.x);
                p.y = start.y + ratio * (end.y - start.y);
                p.z = start.z + ratio * (end.z - start.z);

                // 线性速度插值（起点从0加速，终点减速到0）
                p.vx = start_vel + ratio * (end_vel - start_vel);
                p.vy = p.vx; p.vz = p.vx;   // 当前示例为3轴同步

                // 加速度仍为简化版（后续可换成真实梯形/S-curve）
                p.ax = 0.0; p.ay = 0.0; p.az = 0.0;

                trajectory.push_back(p);
            }
            current_time += segment_time;
        }

        return trajectory;
    }

private:
    double calculateJunctionVelocity(const Waypoint3D& prev, const Waypoint3D& curr, const Waypoint3D& next) {
        double dx1 = curr.x - prev.x, dy1 = curr.y - prev.y, dz1 = curr.z - prev.z;
        double dx2 = next.x - curr.x, dy2 = next.y - curr.y, dz2 = next.z - curr.z;

        double len1 = std::sqrt(dx1*dx1 + dy1*dy1 + dz1*dz1);
        double len2 = std::sqrt(dx2*dx2 + dy2*dy2 + dz2*dz2);
        if (len1 < 1e-6 || len2 < 1e-6) return max_vel;

        double cos_theta = (dx1*dx2 + dy1*dy2 + dz1*dz2) / (len1 * len2);
        cos_theta = std::max(-1.0, std::min(1.0, cos_theta));

        double sin_theta = std::sqrt(1 - cos_theta * cos_theta);
        return std::sqrt(2 * max_acc * junction_deviation * (1 - cos_theta) / sin_theta);
    }

    double calculateTrapezoidTime(const Waypoint3D& start, const Waypoint3D& end,
                                  double start_vel, double end_vel) {
        double dx = end.x - start.x, dy = end.y - start.y, dz = end.z - start.z;
        double distance = std::sqrt(dx*dx + dy*dy + dz*dz);
        // 简化平均速度估算（起点从0、终点到0时会自动产生加速/减速效果）
        return distance / ((start_vel + end_vel) / 2.0 + 1e-6);
    }
};

// ====================== 使用示例 ======================
int main() {
    KlipperStylePlanner planner;
    planner.max_vel = 80.0;
    planner.max_acc = 800.0;
    planner.junction_deviation = 0.15;

    std::vector<Waypoint3D> waypoints = {
        {0, 0, 0}, {10, 15, 5}, {25, 30, 20}, {15, 25, 35}, {30, 10, 40}
    };

    auto traj = planner.plan(waypoints);

    // 保存为 CSV（供 Python 可视化使用）
    std::ofstream file("trajectory04.csv");
    file << "time,x,y,z,vx,vy,vz,ax,ay,az\n";
    for (const auto& p : traj) {
        file << p.time << "," << p.x << "," << p.y << "," << p.z << ","
             << p.vx << "," << p.vy << "," << p.vz << ","
             << p.ax << "," << p.ay << "," << p.az << "\n";
    }
    std::cout << "轨迹已保存到 trajectory04.csv (起点速度=0, 终点速度=0)\n";

    // 打印前10个点预览
    std::cout << "Time\tX\tY\tZ\tVx\n";
    for (size_t i = 0; i < std::min(10ul, traj.size()); ++i) {
        const auto& p = traj[i];
        std::cout << p.time << "\t" << p.x << "\t" << p.y << "\t" << p.z << "\t" << p.vx << std::endl;
    }

    return 0;
}