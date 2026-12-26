"""离线 AST 加载辅助模块。

在不导入 rclpy / Isaac Sim / GPU 依赖、也不改动生产入口的前提下，
从 src/*.py 源码树中精确提取纯算法函数与常量到隔离命名空间，
确保 pytest 始终直接验证仓库真实代码。
"""

from __future__ import annotations

import ast
import collections
import heapq
import math
import pathlib
from types import SimpleNamespace
from typing import Any

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"


def _extract_nodes(
    rel_path: str,
    names: set[str],
    skip_assign_targets: set[str] | None = None,
) -> ast.Module:
    """从指定源文件 AST 中按名称提取变量赋值与函数定义节点。"""
    source = (SRC_DIR / rel_path).read_text(encoding="utf-8")
    tree = ast.parse(source, filename=rel_path)
    selected: list[ast.stmt] = []
    skip = skip_assign_targets or set()

    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in names:
            selected.append(node)
        elif isinstance(node, ast.Assign):
            targets = {
                t.id for t in node.targets if isinstance(t, ast.Name)
            } | {
                elt.id
                for t in node.targets
                if isinstance(t, ast.Tuple)
                for elt in t.elts
                if isinstance(elt, ast.Name)
            }
            if targets & names and not (targets & skip):
                selected.append(node)

    mod = ast.Module(body=selected, type_ignores=[])
    ast.fix_missing_locations(mod)
    return mod


def load_nav_planner() -> SimpleNamespace:
    """加载 src/nav_planner_node.py 中的纯建图、代价图、A* 与跟踪函数。"""
    names = {
        "RES",
        "OX",
        "OY",
        "W",
        "H",
        "LO_OCC",
        "LO_FREE",
        "LO_CLAMP",
        "R_LETHAL",
        "R_SOFT",
        "logodds",
        "GOALS",
        "NAMES",
        "V_MAX",
        "W_MAX",
        "V_MIN",
        "LOOKAHEAD",
        "GOAL_TOL",
        "REPLAN_DT",
        "TURN_IN_PLACE_RAD",
        "WAIT_FIRST_ODOM_S",
        "STATE",
        "w2c",
        "c2w",
        "integrate_scan",
        "_neighbour8",
        "build_costmap",
        "astar",
        "find_nearest_safe_cell",
        "plan_with_fallback",
        "pure_pursuit",
    }
    ns: dict[str, Any] = {
        "math": math,
        "np": np,
        "heapq": heapq,
        "deque": collections.deque,
    }
    mod = _extract_nodes("nav_planner_node.py", names)
    exec(compile(mod, str(SRC_DIR / "nav_planner_node.py"), "exec"), ns)
    return SimpleNamespace(**ns)


def load_avoid_controller() -> SimpleNamespace:
    """加载 src/ros_avoid_controller.py 中的扇区测距、卡死窗口与速度常量。"""
    names = {
        "sector_min",
        "V_MAX",
        "W_MAX",
        "HIST_MAXLEN",
        "STUCK_WINDOW_S",
        "RECOVER_DURATION_S",
        "RECOVER_MAX_WALL_S",
        "WAIT_FIRST_ODOM_S",
        "calc_displacement_since",
        "is_in_recovery",
    }
    ns: dict[str, Any] = {"math": math}
    mod = _extract_nodes("ros_avoid_controller.py", names)
    exec(compile(mod, str(SRC_DIR / "ros_avoid_controller.py"), "exec"), ns)
    return SimpleNamespace(**ns)


class DummyTime:
    """替代 builtin_interfaces.msg.Time 的轻量时间戳桩对象。"""

    def __init__(self) -> None:
        self.sec = 0
        self.nanosec = 0


def load_sim_helpers(filename: str = "ros_nav_sim.py") -> SimpleNamespace:
    """加载仿真脚本中的时间戳、AABB 射线求交与解析式 LiDAR 函数。"""
    names = {
        "ROOM",
        "HALF",
        "N_RAYS",
        "FOV",
        "RANGE_MAX",
        "SENSE_OFF",
        "MAX_CMD_V",
        "MAX_CMD_W",
        "MAX_SPIN_EVENTS",
        "sanitize_cmd_vel",
        "drain_callbacks",
        "sim_stamp",
        "_ray_box",
        "laser_scan_analytic",
    }
    ns: dict[str, Any] = {
        "math": math,
        "_Time": DummyTime,
        "OBST": [],
    }
    mod = _extract_nodes(filename, names)
    exec(compile(mod, str(SRC_DIR / filename), "exec"), ns)
    return SimpleNamespace(**ns)
