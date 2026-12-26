"""避障扇区测距、解析式 2D LiDAR 与仿真时间戳离线单元测试。"""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest

from _loader import load_avoid_controller, load_sim_helpers


def _make_scan(
    ranges: list[float],
    angle_min: float = -1.5,
    angle_increment: float = 0.25,
    range_max: float = 3.5,
) -> SimpleNamespace:
    return SimpleNamespace(
        ranges=ranges,
        angle_min=angle_min,
        angle_increment=angle_increment,
        range_max=range_max,
    )


class TestSectorMin:
    """ros_avoid_controller.sector_min 测试。"""

    def test_returns_valid_minimum_ignoring_noise_and_out_of_range(self) -> None:
        ctrl = load_avoid_controller()
        # 角度从 -1.0 到 +1.0，步长 0.5（5 条）
        scan = _make_scan(
            [0.01, float("nan"), 1.2, 0.85, 3.8],
            angle_min=-1.0,
            angle_increment=0.5,
            range_max=3.5,
        )
        assert math.isclose(ctrl.sector_min(scan, -1.0, 1.0), 0.85, abs_tol=1e-9)

    def test_returns_range_max_when_all_filtered(self) -> None:
        ctrl = load_avoid_controller()
        scan = _make_scan([0.0, 3.5, float("inf")], -0.5, 0.5, 3.5)
        assert math.isclose(ctrl.sector_min(scan, -0.5, 0.5), 3.5, abs_tol=1e-9)

    def test_empty_or_zero_increment_guarded(self) -> None:
        ctrl = load_avoid_controller()
        assert ctrl.sector_min(_make_scan([], -1.0, 0.1, 3.5), -0.5, 0.5) == 9.9
        assert ctrl.sector_min(_make_scan([1.0, 2.0], -1.0, 0.0, 3.5), -0.5, 0.5) == 9.9
        # 无效反转扇区保持原有返回语义
        assert ctrl.sector_min(_make_scan([1.0, 2.0, 3.0], -1.0, 0.5, 3.5), 0.5, -0.5) == 9.9


class TestStuckDetectionAndRecovery:
    """P0-02：卡死历史队列容量、反向窗口查找与仿真时钟脱困回归测试。"""

    def test_hist_capacity_covers_3s_at_30hz(self) -> None:
        ctrl = load_avoid_controller()
        # 30 Hz 下 3.0 s 至少需要 90 帧，当前 maxlen=256 应留出充足余量
        assert ctrl.HIST_MAXLEN >= 180
        assert ctrl.WAIT_FIRST_ODOM_S >= 60.0

    def test_calc_displacement_picks_most_recent_sample_in_window(self) -> None:
        import collections

        ctrl = load_avoid_controller()
        hist = collections.deque(maxlen=ctrl.HIST_MAXLEN)
        # 模拟 30 Hz 共 150 帧（5.0 s）：前 2 s 移动了 1.0 m，后 3 s 完全卡住不动
        for i in range(151):
            sim_t = i / 30.0
            x = min(1.0, sim_t * 0.5) if sim_t <= 2.0 else 1.0
            hist.append((sim_t, x, 0.0))

        # 反向查找必须命中 sim_t=2.0（位移 0.0），而不是最老的 sim_t=0.0（位移 1.0）
        disp = ctrl.calc_displacement_since(hist, 5.0, 1.0, 0.0)
        assert disp is not None
        assert math.isclose(disp, 0.0, abs_tol=1e-6)

        # 窗口未满 3.0 s 时返回 None
        short_hist = collections.deque([(0.0, 0.0, 0.0), (1.0, 0.1, 0.0)], maxlen=ctrl.HIST_MAXLEN)
        assert ctrl.calc_displacement_since(short_hist, 2.0, 0.1, 0.0) is None

    def test_recovery_not_truncated_by_slow_wall_clock(self) -> None:
        ctrl = load_avoid_controller()
        # 0.1x 慢速离屏下，1.2 s 仿真脱困耗时约 11.1 s 墙钟，不得被旧 8.0 s 上限提前截断
        assert ctrl.is_in_recovery(recover_until=10.2, sim_t=9.8, recover_wall0=100.0, now=111.5) is True
        # 超过仿真脱困截止时间后必须退出
        assert ctrl.is_in_recovery(recover_until=10.2, sim_t=10.2, recover_wall0=100.0, now=105.0) is False
        # 超过墙钟僵死保护上限后必须退出
        assert ctrl.is_in_recovery(recover_until=10.2, sim_t=9.8, recover_wall0=100.0, now=135.0) is False


@pytest.mark.parametrize("sim_file", ["ros_nav_sim.py", "ros_sweeper_sim.py"])
class TestSimGeometryAndStamp:
    """两个仿真脚本中几何射线求交与仿真时间戳的对齐测试。"""

    def test_sim_stamp_conversion(self, sim_file: str) -> None:
        sim = load_sim_helpers(sim_file)
        s0 = sim.sim_stamp(0.0)
        assert (s0.sec, s0.nanosec) == (0, 0)

        s1 = sim.sim_stamp(2.25)
        assert s1.sec == 2
        assert s1.nanosec == 250_000_000

    def test_ray_box_hit_miss_behind_and_inside(self, sim_file: str) -> None:
        sim = load_sim_helpers(sim_file)
        box = (1.0, 2.0, -0.5, 0.5)

        hit = sim._ray_box(0.0, 0.0, 1.0, 0.0, box)
        assert hit is not None and math.isclose(hit, 1.0, abs_tol=1e-9)

        # 平行且在 Y 区间外
        assert sim._ray_box(0.0, 1.0, 1.0, 0.0, box) is None
        # 背向盒体不得命中
        assert sim._ray_box(0.0, 0.0, -1.0, 0.0, box) is None
        # 超过 RANGE_MAX（3.5 m）不得命中
        assert sim._ray_box(-3.0, 0.0, 1.0, 0.0, box) is None
        # 起点位于盒内返回 0.0
        assert sim._ray_box(1.5, 0.0, 1.0, 0.0, box) == 0.0

    def test_laser_scan_analytic_bounds_and_obstacle(self, sim_file: str) -> None:
        sim = load_sim_helpers(sim_file)
        ranges_open = sim.laser_scan_analytic(0.0, 0.0, 0.0)
        assert len(ranges_open) == sim.N_RAYS
        assert all(0.02 <= r <= sim.RANGE_MAX for r in ranges_open)
        # 房间中心无障碍，正前方距东墙 4.0 m -> 被 range_max=3.5 m 截断
        center_idx = sim.N_RAYS // 2
        assert math.isclose(ranges_open[center_idx], sim.RANGE_MAX, abs_tol=1e-9)

        # 在机器人正前方放置家具包围盒 [1.2, 1.8] x [-0.5, 0.5]
        sim.OBST.append((1.2, 1.8, -0.5, 0.5))
        ranges_hit = sim.laser_scan_analytic(0.0, 0.0, 0.0)
        assert math.isclose(ranges_hit[center_idx], 1.2, abs_tol=1e-6)

    @pytest.mark.parametrize(
        ("v", "w", "expected"),
        [
            (0.3, -0.5, (0.3, -0.5)),
            (2.5, -3.0, (0.80, -1.50)),
            (-2.5, 3.0, (-0.80, 1.50)),
            (float("nan"), 0.0, None),
            (0.2, float("inf"), None),
            (float("-inf"), 0.0, None),
        ],
    )
    def test_sanitize_cmd_vel_filters_and_clamps(
        self, sim_file: str, v: float, w: float, expected: tuple[float, float] | None
    ) -> None:
        sim = load_sim_helpers(sim_file)
        assert sim.sanitize_cmd_vel(v, w) == expected

    def test_drain_callbacks_bounded_and_early_exit(self, sim_file: str) -> None:
        sim = load_sim_helpers(sim_file)
        state = {"pending": 5, "seq": 0}

        def fake_spin() -> None:
            if state["pending"] > 0:
                state["pending"] -= 1
                state["seq"] += 1

        # 排干 5 个就绪回调后立即停止
        count = sim.drain_callbacks(fake_spin, lambda: state["seq"], max_events=64)
        assert count == 5
        assert state["pending"] == 0

        # 持续有新回调时必须严格受 max_events 上限约束
        inf_state = {"seq": 0}

        def always_ready() -> None:
            inf_state["seq"] += 1

        capped = sim.drain_callbacks(always_ready, lambda: inf_state["seq"], max_events=7)
        assert capped == 7
