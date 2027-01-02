"""v5 GPU 并行平滑 Sim-to-Real PPO 训练脚本（3 种子独立训练，RTX 5090 GPU 1）。

设计原则（严格保留 v4 文件零改动）：
1. 继承并复用 `GPUDynamicAvoidEnv` 纯程序化 5 类随机原型（绝不接触 8 个基准场景坐标，
   严格保持 `v_min=0.0`、`OBS_DIM=64` 与 v4 权重推理接口 100% 兼容）；
2. Sim-to-Real 物理扰动域随机化（每回合独立采样）：
   - 激光测距高斯噪声 `0.02–0.05 m`；
   - 激光随机射线丢点 `5%–15%`（丢点回传 `MAX_LIDAR_RANGE`）；
   - 轮速增益 / 打滑偏差 `±10%–15%`（覆盖 `[0.85, 1.15]`）；
   - 随机控制延迟 `0–2` 拍（GPU 环形命令队列）；
   - 行人速度观测高斯噪声 `0.03–0.08 m/s`（仅作用于有效行人槽位）；
3. 显式平滑奖励升级：在安全缓冲与碰撞强惩罚之上加入显式角加速度（L1+L2）、
   线加速度（L1+L2）、角/线加加速度（jerk）与动作变化率（action-rate）惩罚，
   目标在保持高无碰成功率前提下把转向平滑度从 v4 的 `1.144 rad/s²` 压至 `~0.5 rad/s²` 附近；
4. 所有 `.pt` 权重与训练日志仅保存到远程 `--out-dir`（`/data/lrq/isaac_sweeper_rl_v5/`），
   同时导出 `< 500 KB` 的纯 NumPy `.npz` 推理权重。
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn

SRC_DIR = pathlib.Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from rl_ppo_env import GPUDynamicAvoidEnv  # noqa: E402
from rl_ppo_policy import (  # noqa: E402
    ACTION_DIM,
    GOAL_TOL,
    K_NEAREST_PEDS,
    MAX_ACCEL_V,
    MAX_ACCEL_W,
    MAX_DECEL_V,
    MAX_LIDAR_RANGE,
    N_RAYS,
    OBS_DIM,
    PED_VEL_SCALE,
    ROBOT_RADIUS,
    V_MAX,
    V_MIN,
    W_MAX,
)
from train_ppo_v4 import ActorCriticMLP, export_actor_to_npz  # noqa: E402


class GPUDynamicAvoidEnvV5(GPUDynamicAvoidEnv):
    """在纯程序化 GPUDynamicAvoidEnv 上叠加 Sim-to-Real 物理扰动与平滑奖励。"""

    def __init__(
        self,
        num_envs: int = 1024,
        *,
        device: str = "cuda:0",
        max_steps: int = 240,
        seed: int = 42,
        eval_mode: bool = False,
        sim2real_mode: str = "random",  # "random" | "clean" | "harsh"
        # 轻量物理平滑奖励（与 PPO 更新中的 CAPS-T/S 平滑正则协同，避免诱发 tanh 饱和）
        w_aw_l1: float = 0.020,
        w_aw_l2: float = 0.015,
        w_av_l1: float = 0.008,
        w_av_l2: float = 0.010,
        w_jerk_w: float = 0.012,
        w_jerk_v: float = 0.005,
        w_act_rate: float = 0.008,
        w_w_reg: float = 0.006,
        collision_penalty: float = 48.0,
        goal_bonus: float = 28.0,
    ) -> None:
        self._v5_ready = False
        self.sim2real_mode = str(sim2real_mode)
        self.w_aw_l1 = float(w_aw_l1)
        self.w_aw_l2 = float(w_aw_l2)
        self.w_av_l1 = float(w_av_l1)
        self.w_av_l2 = float(w_av_l2)
        self.w_jerk_w = float(w_jerk_w)
        self.w_jerk_v = float(w_jerk_v)
        self.w_act_rate = float(w_act_rate)
        self.w_w_reg = float(w_w_reg)
        self.collision_penalty = float(collision_penalty)
        self.goal_bonus = float(goal_bonus)

        # 关闭父类轻量噪声，统一使用 v5 精确 Sim-to-Real 物理扰动管线
        super().__init__(
            num_envs=num_envs,
            device=device,
            max_steps=max_steps,
            seed=seed,
            eval_mode=eval_mode,
            obs_noise=False,
        )

        b = self.num_envs
        dev = self.device
        # 每环境独立的 Sim-to-Real 扰动参数
        self.lidar_noise_std = torch.zeros(b, device=dev, dtype=torch.float32)
        self.lidar_dropout_prob = torch.zeros(b, device=dev, dtype=torch.float32)
        self.v_gain = torch.ones(b, device=dev, dtype=torch.float32)
        self.w_gain = torch.ones(b, device=dev, dtype=torch.float32)
        self.delay_steps = torch.zeros(b, device=dev, dtype=torch.int64)
        self.ped_vel_noise_std = torch.zeros(b, device=dev, dtype=torch.float32)

        # 0–2 拍动作延迟环形队列 [B, 3, 2]（存 pre-tanh raw_action）
        self.cmd_queue = torch.zeros((b, 3, ACTION_DIM), device=dev, dtype=torch.float32)
        self.prev_a_v = torch.zeros(b, device=dev, dtype=torch.float32)
        self.prev_a_w = torch.zeros(b, device=dev, dtype=torch.float32)
        self.prev_raw_tanh = torch.zeros((b, ACTION_DIM), device=dev, dtype=torch.float32)

        # 每回合平滑度统计（|Δw|/dt 均值，单位 rad/s²，严格对齐基准评估指标）
        self.ep_smooth_sum = torch.zeros(b, device=dev, dtype=torch.float32)
        self.ep_smooth_steps = torch.zeros(b, device=dev, dtype=torch.int64)
        self.last_done_smooth = torch.zeros(b, device=dev, dtype=torch.float32)

        self._v5_ready = True
        self._reset_v5_buffers(torch.arange(b, device=dev, dtype=torch.int64))

    def _sample_perturbations(self, env_ids: torch.Tensor) -> None:
        n = int(env_ids.numel())
        if n == 0:
            return
        dev = self.device
        gen = self.torch_gen

        if self.sim2real_mode == "clean":
            self.lidar_noise_std[env_ids] = 0.0
            self.lidar_dropout_prob[env_ids] = 0.0
            self.v_gain[env_ids] = 1.0
            self.w_gain[env_ids] = 1.0
            self.delay_steps[env_ids] = 0
            self.ped_vel_noise_std[env_ids] = 0.0
        elif self.sim2real_mode == "harsh":
            # 固定严苛评估配置：0.035m 激光噪声 + 10% 丢点 + ±12% 轮速打滑 + 1 拍延迟 + 0.04 m/s 速度噪声
            self.lidar_noise_std[env_ids] = 0.035
            self.lidar_dropout_prob[env_ids] = 0.10
            self.v_gain[env_ids] = 0.88 + 0.24 * torch.rand(n, generator=gen, device=dev)
            self.w_gain[env_ids] = 0.88 + 0.24 * torch.rand(n, generator=gen, device=dev)
            self.delay_steps[env_ids] = 1
            self.ped_vel_noise_std[env_ids] = 0.04
        else:
            # 训练域随机化：噪声 0.02–0.05m、丢点 5%–15%、打滑 ±10%–15%、延迟 0–2 拍、行人速度噪声 0.03–0.08m/s
            # 其中 10% 回合保留轻微干净样本，防止策略对干净基准过度保守
            clean_mask = torch.rand(n, generator=gen, device=dev) < 0.10
            ln = 0.02 + 0.03 * torch.rand(n, generator=gen, device=dev)
            dp = 0.05 + 0.10 * torch.rand(n, generator=gen, device=dev)
            vg = 0.85 + 0.30 * torch.rand(n, generator=gen, device=dev)
            wg = 0.85 + 0.30 * torch.rand(n, generator=gen, device=dev)
            dl = torch.randint(0, 3, (n,), generator=gen, device=dev, dtype=torch.int64)
            pn = 0.03 + 0.05 * torch.rand(n, generator=gen, device=dev)

            self.lidar_noise_std[env_ids] = torch.where(clean_mask, torch.zeros_like(ln), ln)
            self.lidar_dropout_prob[env_ids] = torch.where(clean_mask, torch.zeros_like(dp), dp)
            self.v_gain[env_ids] = torch.where(clean_mask, torch.ones_like(vg), vg)
            self.w_gain[env_ids] = torch.where(clean_mask, torch.ones_like(wg), wg)
            self.delay_steps[env_ids] = torch.where(clean_mask, torch.zeros_like(dl), dl)
            self.ped_vel_noise_std[env_ids] = torch.where(clean_mask, torch.zeros_like(pn), pn)

    def _reset_v5_buffers(self, env_ids: torch.Tensor) -> None:
        n = int(env_ids.numel())
        if n == 0:
            return
        self._sample_perturbations(env_ids)

        # 用初始速度反算 pre-tanh 动作填入延迟队列，避免第 0 拍无故跳变
        v0 = self.vel[env_ids, 0]
        w0 = self.vel[env_ids, 1]
        av = torch.clamp(2.0 * (v0 - float(V_MIN)) / float(V_MAX - V_MIN) - 1.0, -0.98, 0.98)
        aw = torch.clamp(w0 / float(W_MAX), -0.98, 0.98)
        raw_v = torch.atanh(av)
        raw_w = torch.atanh(aw)
        init_raw = torch.stack([raw_v, raw_w], dim=-1)  # [n, 2]
        self.cmd_queue[env_ids] = init_raw[:, None, :].expand(n, 3, ACTION_DIM)
        self.prev_raw_tanh[env_ids] = torch.stack([av, aw], dim=-1)
        self.prev_a_v[env_ids] = 0.0
        self.prev_a_w[env_ids] = 0.0
        self.ep_smooth_sum[env_ids] = 0.0
        self.ep_smooth_steps[env_ids] = 0

    def reset_envs(self, env_ids: torch.Tensor) -> None:
        super().reset_envs(env_ids)
        if self._v5_ready:
            self._reset_v5_buffers(env_ids)

    def get_observations(self) -> torch.Tensor:
        """构建 64 维观测并注入 Sim-to-Real 激光噪声/丢点与行人速度观测噪声。"""
        obs = super().get_observations()
        if self.sim2real_mode == "clean":
            return obs

        gen = self.torch_gen
        dev = self.device
        # 1) 激光测距高斯噪声（单位：m -> 归一化到 / MAX_LIDAR_RANGE）
        lidar_norm = obs[:, :N_RAYS]
        lidar_m = lidar_norm * float(MAX_LIDAR_RANGE)
        noise_std = self.lidar_noise_std[:, None]
        lidar_m = lidar_m + torch.randn(lidar_m.shape, generator=gen, device=dev) * noise_std
        lidar_m = torch.clamp(lidar_m, 0.0, float(MAX_LIDAR_RANGE))

        # 2) 随机射线丢点（模拟真实 2D 激光漏检/吸光回传 MAX_LIDAR_RANGE）
        drop_prob = self.lidar_dropout_prob[:, None]
        drop_mask = torch.rand(lidar_m.shape, generator=gen, device=dev) < drop_prob
        lidar_m = torch.where(drop_mask, torch.full_like(lidar_m, float(MAX_LIDAR_RANGE)), lidar_m)
        obs[:, :N_RAYS] = lidar_m / float(MAX_LIDAR_RANGE)

        # 3) 行人速度观测噪声（仅加在有效行人槽位，保持空槽严格为 0）
        p_std = (self.ped_vel_noise_std / float(PED_VEL_SCALE))[:, None]
        for slot in range(K_NEAREST_PEDS):
            base = 44 + slot * 6
            active_slot = obs[:, base + 4] > 1e-6  # 半径 > 0 视为有效行人
            vx_noise = torch.randn((self.num_envs,), generator=gen, device=dev) * p_std[:, 0]
            vy_noise = torch.randn((self.num_envs,), generator=gen, device=dev) * p_std[:, 0]
            obs[:, base + 2] = torch.where(
                active_slot,
                torch.clamp(obs[:, base + 2] + vx_noise, -1.5, 1.5),
                obs[:, base + 2],
            )
            obs[:, base + 3] = torch.where(
                active_slot,
                torch.clamp(obs[:, base + 3] + vy_noise, -1.5, 1.5),
                obs[:, base + 3],
            )

        return obs

    def step(
        self, raw_action: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
        """执行带 0–2 拍延迟、±10–15% 轮速打滑偏差与显式平滑奖励的并行仿真步。"""
        idx_b = torch.arange(self.num_envs, device=self.device)
        raw_clamped = torch.clamp(raw_action, -12.0, 12.0)
        cur_raw_tanh = torch.tanh(raw_clamped)

        # 1) 写入控制延迟环形队列并取出延迟后的执行动作
        self.cmd_queue[:, 1:, :] = self.cmd_queue[:, :-1, :].clone()
        self.cmd_queue[:, 0, :] = raw_clamped
        delayed_raw = self.cmd_queue[idx_b, self.delay_steps]  # [B, 2]

        a_tanh = torch.tanh(delayed_raw)
        cmd_v = float(V_MIN) + 0.5 * (a_tanh[:, 0] + 1.0) * float(V_MAX - V_MIN)
        cmd_w = a_tanh[:, 1] * float(W_MAX)
        cmd_v = torch.clamp(cmd_v, float(V_MIN), float(V_MAX))
        cmd_w = torch.clamp(cmd_w, -float(W_MAX), float(W_MAX))

        # 注意：必须 .clone() 断开张量视图，防止下方原地写入 self.vel / self.pose 后导致差分为 0
        cur_v = self.vel[:, 0].clone()
        cur_w = self.vel[:, 1].clone()
        next_v = torch.clamp(cmd_v, cur_v - float(MAX_DECEL_V * self.dt), cur_v + float(MAX_ACCEL_V * self.dt))
        next_w = torch.clamp(cmd_w, cur_w - float(MAX_ACCEL_W * self.dt), cur_w + float(MAX_ACCEL_W * self.dt))

        # 2) 物理打滑偏差作用于真实底盘积分（里程计观测仍保持控制器预期速度）
        exec_v = torch.clamp(next_v * self.v_gain, 0.0, float(V_MAX) * 1.15)
        exec_w = torch.clamp(next_w * self.w_gain, -float(W_MAX) * 1.15, float(W_MAX) * 1.15)

        x = self.pose[:, 0].clone()
        y = self.pose[:, 1].clone()
        yaw = self.pose[:, 2].clone()
        small = torch.abs(exec_w) < 1e-5
        safe_w = torch.where(small, torch.ones_like(exec_w), exec_w)
        r = exec_v / safe_w
        nyaw = yaw + exec_w * self.dt
        nx_lin = x + exec_v * torch.cos(yaw) * self.dt
        ny_lin = y + exec_v * torch.sin(yaw) * self.dt
        nx_arc = x + r * (torch.sin(nyaw) - torch.sin(yaw))
        ny_arc = y + r * (torch.cos(yaw) - torch.cos(nyaw))

        self.pose[:, 0] = torch.where(small, nx_lin, nx_arc)
        self.pose[:, 1] = torch.where(small, ny_lin, ny_arc)
        self.pose[:, 2] = torch.atan2(torch.sin(nyaw), torch.cos(nyaw))
        self.prev_vel[:, 0] = cur_v
        self.prev_vel[:, 1] = cur_w
        self.vel[:, 0] = next_v
        self.vel[:, 1] = next_w

        # 3) 计算平滑度（角加速度、线加速度、加加速度 jerk 与动作变化率）
        a_v = (next_v - cur_v) / self.dt
        a_w = (next_w - cur_w) / self.dt
        j_v = (a_v - self.prev_a_v) / self.dt
        j_w = (a_w - self.prev_a_w) / self.dt
        d_raw = cur_raw_tanh - self.prev_raw_tanh

        abs_aw = torch.abs(a_w)
        self.ep_smooth_sum += abs_aw
        self.ep_smooth_steps += 1
        self.prev_a_v = a_v
        self.prev_a_w = a_w
        self.prev_raw_tanh = cur_raw_tanh

        self.step_count += 1
        self.sim_time += self.dt

        # 4) 推进后净距、终止条件与奖励
        ped_x, ped_y, _, _ = self._dynamic_states(self.sim_time)
        static_clr, dyn_clr, total_clr = self._compute_clearances(ped_x, ped_y)
        self.ep_min_clr = torch.minimum(self.ep_min_clr, total_clr)

        goal = self.paths[:, -1, :]
        goal_dist = torch.hypot(goal[:, 0] - self.pose[:, 0], goal[:, 1] - self.pose[:, 1])
        s_rem = self._compute_path_remaining_dist()
        progress = self.prev_s_rem - s_rem
        self.prev_s_rem = s_rem
        self.prev_goal_dist = goal_dist

        collided = total_clr <= 0.0
        reached = (~collided) & (goal_dist <= float(GOAL_TOL))
        timeout = (~collided) & (~reached) & (self.step_count >= self.max_steps)
        terminated = collided | reached
        truncated = timeout
        done = terminated | truncated

        # 密集路径进度 + 轻微时间惩罚
        reward = 3.6 * progress - 0.032

        # 静态安全缓冲（略高于 v4，应对激光噪声与丢点）
        st_pen = torch.clamp((0.24 - static_clr) / 0.24, 0.0, 1.0)
        st_hard = torch.clamp((0.11 - static_clr) / 0.11, 0.0, 1.0)
        reward -= 0.48 * st_pen + 0.95 * st_hard

        # 动态行人安全缓冲（更早平滑绕让，兼顾噪声与打滑裕度）
        dy_pen = torch.clamp((0.50 - dyn_clr) / 0.50, 0.0, 1.0)
        dy_hard = torch.clamp((0.18 - dyn_clr) / 0.18, 0.0, 1.0)
        reward -= 0.80 * dy_pen + 1.70 * dy_hard

        # 显式角/线加速度 + jerk + action-rate 平滑惩罚（强化角速度平滑权重抑制抖动）
        reward -= self.w_aw_l1 * abs_aw + self.w_aw_l2 * (a_w * a_w)
        reward -= self.w_av_l1 * torch.abs(a_v) + self.w_av_l2 * (a_v * a_v)
        reward -= self.w_jerk_w * (j_w / 22.0) ** 2 + self.w_jerk_v * (j_v / 15.0) ** 2
        reward -= self.w_act_rate * (0.35 * (d_raw[:, 0] ** 2) + 1.5 * (d_raw[:, 1] ** 2))
        reward -= self.w_w_reg * (next_w / float(W_MAX)) ** 2

        # 终止奖金/惩罚
        reward = torch.where(reached, reward + self.goal_bonus, reward)
        reward = torch.where(collided, reward - self.collision_penalty, reward)

        self.ep_return += reward
        self.ep_len += 1

        finished_ids = torch.nonzero(done, as_tuple=False).squeeze(-1)
        info: dict[str, Any] = {
            "done_count": int(finished_ids.numel()),
            "safe_reached": 0,
            "collided": 0,
            "timeout": 0,
            "mean_return": 0.0,
            "mean_ep_len": 0.0,
            "mean_min_clr": 0.0,
            "mean_smooth": 0.0,
        }
        if finished_ids.numel() > 0:
            ep_sm = self.ep_smooth_sum[finished_ids] / torch.clamp(self.ep_smooth_steps[finished_ids].float(), min=1.0)
            self.last_done_return[finished_ids] = self.ep_return[finished_ids]
            self.last_done_len[finished_ids] = self.ep_len[finished_ids]
            self.last_done_min_clr[finished_ids] = self.ep_min_clr[finished_ids]
            self.last_done_smooth[finished_ids] = ep_sm
            self.last_done_reached[finished_ids] = reached[finished_ids]
            self.last_done_collided[finished_ids] = collided[finished_ids]
            self.last_done_timeout[finished_ids] = timeout[finished_ids]

            info["safe_reached"] = int(torch.sum(reached[finished_ids]).item())
            info["collided"] = int(torch.sum(collided[finished_ids]).item())
            info["timeout"] = int(torch.sum(timeout[finished_ids]).item())
            info["mean_return"] = float(torch.mean(self.ep_return[finished_ids]).item())
            info["mean_ep_len"] = float(torch.mean(self.ep_len[finished_ids].float()).item())
            info["mean_min_clr"] = float(torch.mean(self.ep_min_clr[finished_ids]).item())
            info["mean_smooth"] = float(torch.mean(ep_sm).item())
            self.reset_envs(finished_ids)

        next_obs = self.get_observations()
        return next_obs, reward, terminated, truncated, info


@torch.no_grad()
def evaluate_policy_v5(
    model: ActorCriticMLP,
    eval_env: GPUDynamicAvoidEnvV5,
    max_eval_steps: int = 240,
) -> dict[str, float]:
    """在固定种子留出随机化验证集上评估无碰成功率、最小净距与转向平滑度。"""
    model.eval()
    eval_env.reset_envs(torch.arange(eval_env.num_envs, device=eval_env.device))
    active = torch.ones(eval_env.num_envs, device=eval_env.device, dtype=torch.bool)
    safe_cnt = 0
    coll_cnt = 0
    to_cnt = 0
    ret_sum = 0.0
    len_sum = 0.0
    clr_sum = 0.0
    sm_sum = 0.0
    done_total = 0

    for _ in range(max_eval_steps):
        if not bool(torch.any(active).item()):
            break
        obs = eval_env.get_observations()
        raw_mu = model.actor_mean(obs)
        _, _, term, trunc, _ = eval_env.step(raw_mu)
        done = term | trunc
        newly_done = active & done
        if bool(torch.any(newly_done).item()):
            ids = torch.nonzero(newly_done, as_tuple=False).squeeze(-1)
            safe_cnt += int(torch.sum(eval_env.last_done_reached[ids]).item())
            coll_cnt += int(torch.sum(eval_env.last_done_collided[ids]).item())
            to_cnt += int(torch.sum(eval_env.last_done_timeout[ids]).item())
            ret_sum += float(torch.sum(eval_env.last_done_return[ids]).item())
            len_sum += float(torch.sum(eval_env.last_done_len[ids].float()).item())
            clr_sum += float(torch.sum(eval_env.last_done_min_clr[ids]).item())
            sm_sum += float(torch.sum(eval_env.last_done_smooth[ids]).item())
            done_total += int(ids.numel())
            active[ids] = False

    n = max(1, done_total)
    model.train()
    return {
        "eval_envs": eval_env.num_envs,
        "done": done_total,
        "success_rate_pct": round(100.0 * safe_cnt / n, 2),
        "collision_rate_pct": round(100.0 * coll_cnt / n, 2),
        "timeout_rate_pct": round(100.0 * to_cnt / n, 2),
        "mean_return": round(ret_sum / n, 3),
        "mean_ep_len": round(len_sum / n, 2),
        "mean_min_clr_m": round(clr_sum / n, 4),
        "smoothness_rad_s2": round(sm_sum / n, 4),
    }


def train_single_seed(seed: int, args: argparse.Namespace, out_dir: pathlib.Path) -> dict[str, Any]:
    """独立运行 1 个随机种子的 PPO-v5 训练并导出检查点与轻量 NumPy `.npz`。"""
    seed_dir = out_dir / f"seed_{seed}"
    seed_dir.mkdir(parents=True, exist_ok=True)
    export_npz = seed_dir / f"rl_ppo_weights_v5_seed{seed}.npz"

    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda:0")

    print(
        f"\n[seed={seed}] init device={torch.cuda.get_device_name(0)} envs={args.num_envs} "
        f"rollout={args.rollout_steps} total_steps={args.total_steps:,} hidden={args.hidden}",
        flush=True,
    )

    smooth_kwargs = {
        "w_aw_l1": args.w_aw_l1,
        "w_aw_l2": args.w_aw_l2,
        "w_av_l1": args.w_av_l1,
        "w_av_l2": args.w_av_l2,
        "w_jerk_w": args.w_jerk_w,
        "w_jerk_v": args.w_jerk_v,
        "w_act_rate": args.w_act_rate,
        "w_w_reg": args.w_w_reg,
        "collision_penalty": args.collision_penalty,
        "goal_bonus": args.goal_bonus,
    }
    env = GPUDynamicAvoidEnvV5(
        num_envs=args.num_envs,
        device="cuda:0",
        max_steps=args.max_ep_steps,
        seed=seed,
        eval_mode=False,
        sim2real_mode="random",
        **smooth_kwargs,
    )
    eval_clean_env = GPUDynamicAvoidEnvV5(
        num_envs=args.eval_envs,
        device="cuda:0",
        max_steps=args.max_ep_steps,
        seed=seed + 9999,
        eval_mode=True,
        sim2real_mode="clean",
        **smooth_kwargs,
    )
    eval_s2r_env = GPUDynamicAvoidEnvV5(
        num_envs=args.eval_envs,
        device="cuda:0",
        max_steps=args.max_ep_steps,
        seed=seed + 19999,
        eval_mode=True,
        sim2real_mode="harsh",
        **smooth_kwargs,
    )

    model = ActorCriticMLP(obs_dim=OBS_DIM, act_dim=ACTION_DIM, hidden=args.hidden).to(device)
    # 收敛初始探索标准差，避免高噪声诱发 tanh 饱和 bang-bang 转向
    with torch.no_grad():
        model.log_std.fill_(float(args.init_log_std))
    actor_params = sum(p.numel() for name, p in model.named_parameters() if name.startswith("actor_"))
    total_params = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, eps=1e-5)

    b = args.num_envs
    t_n = args.rollout_steps
    batch_size = b * t_n
    num_updates = max(1, args.total_steps // batch_size)

    obs_buf = torch.zeros((t_n, b, OBS_DIM), device=device, dtype=torch.float32)
    next_obs_buf = torch.zeros((t_n, b, OBS_DIM), device=device, dtype=torch.float32)
    act_buf = torch.zeros((t_n, b, ACTION_DIM), device=device, dtype=torch.float32)
    logp_buf = torch.zeros((t_n, b), device=device, dtype=torch.float32)
    rew_buf = torch.zeros((t_n, b), device=device, dtype=torch.float32)
    term_buf = torch.zeros((t_n, b), device=device, dtype=torch.float32)
    trunc_buf = torch.zeros((t_n, b), device=device, dtype=torch.float32)
    val_buf = torch.zeros((t_n, b), device=device, dtype=torch.float32)

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    next_obs = env.get_observations()
    global_step = 0
    best_score = -1e9
    best_eval: dict[str, Any] = {}
    history: list[dict[str, Any]] = []
    t_start = time.perf_counter()

    win_done = win_safe = win_coll = win_to = 0
    win_ret = win_len = win_clr = win_sm = 0.0

    for update in range(1, num_updates + 1):
        frac = 1.0 - (update - 1) / float(num_updates)
        optimizer.param_groups[0]["lr"] = args.lr * max(0.06, frac)
        cur_ent_coef = args.ent_coef * max(0.12, frac)

        if update > 1 and update % args.pool_refresh_every == 0:
            env.refresh_pool_slice(count=512)

        t_up0 = time.perf_counter()
        for step in range(t_n):
            global_step += b
            obs_buf[step] = next_obs
            with torch.no_grad():
                act, logp, _, val = model.get_action_and_value(next_obs)
            act_buf[step] = act
            logp_buf[step] = logp
            val_buf[step] = val

            next_obs, rew, term, trunc, info = env.step(act)
            next_obs_buf[step] = next_obs
            rew_buf[step] = rew
            term_buf[step] = term.float()
            trunc_buf[step] = trunc.float()

            dc = info["done_count"]
            if dc > 0:
                win_done += dc
                win_safe += info["safe_reached"]
                win_coll += info["collided"]
                win_to += info["timeout"]
                win_ret += info["mean_return"] * dc
                win_len += info["mean_ep_len"] * dc
                win_clr += info["mean_min_clr"] * dc
                win_sm += info["mean_smooth"] * dc

        with torch.no_grad():
            next_val = model.get_value(next_obs)
            advantages = torch.zeros_like(rew_buf)
            last_gae = torch.zeros(b, device=device, dtype=torch.float32)
            for step in reversed(range(t_n)):
                next_values = next_val if step == t_n - 1 else val_buf[step + 1]
                non_terminal = 1.0 - term_buf[step]
                not_done = 1.0 - torch.clamp(term_buf[step] + trunc_buf[step], 0.0, 1.0)
                delta = rew_buf[step] + args.gamma * next_values * non_terminal - val_buf[step]
                last_gae = delta + args.gamma * args.gae_lambda * not_done * last_gae
                advantages[step] = last_gae
            returns = advantages + val_buf

        b_obs = obs_buf.reshape(batch_size, OBS_DIM)
        b_next_obs = next_obs_buf.reshape(batch_size, OBS_DIM)
        b_not_done = (1.0 - torch.clamp(term_buf + trunc_buf, 0.0, 1.0)).reshape(batch_size)
        b_act = act_buf.reshape(batch_size, ACTION_DIM)
        b_logp = logp_buf.reshape(batch_size)
        b_adv = advantages.reshape(batch_size)
        b_ret = returns.reshape(batch_size)
        b_val = val_buf.reshape(batch_size)

        pg_losses: list[float] = []
        vf_losses: list[float] = []
        ent_vals: list[float] = []
        kl_vals: list[float] = []
        caps_vals: list[float] = []
        inds = torch.arange(batch_size, device=device)

        for _ in range(args.update_epochs):
            perm = inds[torch.randperm(batch_size, device=device)]
            for start in range(0, batch_size, args.minibatch_size):
                mb = perm[start : start + args.minibatch_size]
                mb_obs = b_obs[mb]
                _, new_logp, ent, new_val = model.get_action_and_value(mb_obs, b_act[mb])
                log_ratio = torch.clamp(new_logp - b_logp[mb], -15.0, 15.0)
                ratio = torch.exp(log_ratio)
                with torch.no_grad():
                    kl_vals.append(((ratio - 1.0) - log_ratio).mean().item())

                mb_adv = b_adv[mb]
                mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)

                pg1 = -mb_adv * ratio
                pg2 = -mb_adv * torch.clamp(ratio, 1.0 - args.clip_coef, 1.0 + args.clip_coef)
                pg_loss = torch.max(pg1, pg2).mean()

                v_clipped = b_val[mb] + torch.clamp(new_val - b_val[mb], -args.clip_coef, args.clip_coef)
                v_loss_unclipped = (new_val - b_ret[mb]) ** 2
                v_loss_clipped = (v_clipped - b_ret[mb]) ** 2
                vf_loss = 0.5 * torch.max(v_loss_unclipped, v_loss_clipped).mean()

                # CAPS-T & CAPS-S（直接作用于确定性 actor_mean，彻底消除高斯探索噪声诱发的 bang-bang 饱和）
                caps_loss = torch.zeros((), device=device)
                if args.caps_t_coef > 0.0 or args.caps_s_coef > 0.0:
                    mu_t = torch.tanh(torch.clamp(model.actor_mean(mb_obs), -12.0, 12.0))
                    v_t = 0.5 * (mu_t[:, 0] + 1.0) * float(V_MAX - V_MIN)
                    w_t = mu_t[:, 1] * float(W_MAX)
                    if args.caps_t_coef > 0.0:
                        mu_n = torch.tanh(torch.clamp(model.actor_mean(b_next_obs[mb]), -12.0, 12.0))
                        v_n = 0.5 * (mu_n[:, 0] + 1.0) * float(V_MAX - V_MIN)
                        w_n = mu_n[:, 1] * float(W_MAX)
                        nd_mask = b_not_done[mb]
                        aw_sq = ((w_n - w_t) / 0.10) ** 2
                        av_sq = ((v_n - v_t) / 0.10) ** 2
                        l_t = torch.sum((aw_sq + 0.20 * av_sq) * nd_mask) / torch.clamp(torch.sum(nd_mask), min=1.0)
                        caps_loss = caps_loss + args.caps_t_coef * l_t
                    if args.caps_s_coef > 0.0:
                        obs_p = mb_obs + torch.randn_like(mb_obs) * float(args.caps_obs_noise)
                        mu_p = torch.tanh(torch.clamp(model.actor_mean(obs_p), -12.0, 12.0))
                        v_p = 0.5 * (mu_p[:, 0] + 1.0) * float(V_MAX - V_MIN)
                        w_p = mu_p[:, 1] * float(W_MAX)
                        l_s = torch.mean(((w_p - w_t) / float(W_MAX)) ** 2 + 0.25 * ((v_p - v_t) / float(V_MAX)) ** 2)
                        caps_loss = caps_loss + args.caps_s_coef * l_s

                ent_loss = ent.mean()
                loss = pg_loss - cur_ent_coef * ent_loss + args.vf_coef * vf_loss + caps_loss

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                optimizer.step()

                pg_losses.append(float(pg_loss.item()))
                vf_losses.append(float(vf_loss.item()))
                ent_vals.append(float(ent_loss.item()))
                caps_vals.append(float(caps_loss.item()))

        torch.cuda.synchronize(device)
        elapsed_up = time.perf_counter() - t_up0
        fps_up = batch_size / max(elapsed_up, 1e-6)
        elapsed_tot = time.perf_counter() - t_start
        fps_tot = global_step / max(elapsed_tot, 1e-6)
        peak_vram_mib = float(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0))

        need_eval = (update == 1) or (update % args.eval_every == 0) or (update == num_updates)
        if need_eval:
            ev_c = evaluate_policy_v5(model, eval_clean_env, max_eval_steps=args.max_ep_steps)
            ev_s = evaluate_policy_v5(model, eval_s2r_env, max_eval_steps=args.max_ep_steps)
            train_sr = round(100.0 * win_safe / max(1, win_done), 2) if win_done else 0.0
            train_cr = round(100.0 * win_coll / max(1, win_done), 2) if win_done else 0.0
            train_ret = round(win_ret / max(1, win_done), 3) if win_done else 0.0
            train_len = round(win_len / max(1, win_done), 2) if win_done else 0.0
            train_clr = round(win_clr / max(1, win_done), 4) if win_done else 0.0
            train_sm = round(win_sm / max(1, win_done), 4) if win_done else 0.0

            rec = {
                "update": update,
                "env_steps": global_step,
                "elapsed_s": round(elapsed_tot, 2),
                "fps_update": round(fps_up, 1),
                "fps_overall": round(fps_tot, 1),
                "peak_vram_mib": round(peak_vram_mib, 2),
                "train_done": win_done,
                "train_success_pct": train_sr,
                "train_collision_pct": train_cr,
                "train_mean_return": train_ret,
                "train_mean_ep_len": train_len,
                "train_mean_min_clr_m": train_clr,
                "train_smoothness_rad_s2": train_sm,
                "pg_loss": round(float(np.mean(pg_losses)), 5),
                "vf_loss": round(float(np.mean(vf_losses)), 5),
                "caps_loss": round(float(np.mean(caps_vals)), 5),
                "entropy": round(float(np.mean(ent_vals)), 4),
                "approx_kl": round(float(np.mean(kl_vals)), 5),
                "eval_clean": ev_c,
                "eval_sim2real": ev_s,
            }
            history.append(rec)
            win_done = win_safe = win_coll = win_to = 0
            win_ret = win_len = win_clr = win_sm = 0.0

            # 综合选模：兼顾干净与 Sim-to-Real 双域无碰成功率、碰撞率与平滑度（超出 0.50 rad/s² 时扣分）
            comb_sr = 0.45 * ev_c["success_rate_pct"] + 0.55 * ev_s["success_rate_pct"]
            comb_col = 0.45 * ev_c["collision_rate_pct"] + 0.55 * ev_s["collision_rate_pct"]
            comb_ret = 0.45 * ev_c["mean_return"] + 0.55 * ev_s["mean_return"]
            comb_sm = 0.45 * ev_c["smoothness_rad_s2"] + 0.55 * ev_s["smoothness_rad_s2"]
            score = comb_sr - 0.35 * comb_col + 0.04 * comb_ret - 5.0 * max(0.0, comb_sm - 0.50)

            marker = ""
            if score >= best_score:
                best_score = score
                best_eval = {
                    "update": update,
                    "env_steps": global_step,
                    "combined_score": round(score, 3),
                    "eval_clean": ev_c,
                    "eval_sim2real": ev_s,
                }
                torch.save(
                    {
                        "model_state_dict": model.state_dict(),
                        "args": vars(args),
                        "seed": seed,
                        "obs_dim": OBS_DIM,
                        "act_dim": ACTION_DIM,
                        "best_eval": best_eval,
                    },
                    seed_dir / "ppo_v5_best.pt",
                )
                export_actor_to_npz(
                    model,
                    export_npz,
                    {
                        "version": "v5",
                        "seed": seed,
                        "env_steps": global_step,
                        "update": update,
                        "eval_clean": ev_c,
                        "eval_sim2real": ev_s,
                        "smooth_weights": smooth_kwargs,
                        "hidden": args.hidden,
                        "actor_params": actor_params,
                    },
                )
                marker = " *BEST*"

            std_w = float(torch.exp(torch.clamp(model.log_std[1], -2.5, 0.6)).item())
            print(
                f"[s{seed} u{update:3d}/{num_updates}] steps={global_step:10,d} | {fps_tot:8,.0f} step/s "
                f"| tr={train_sr:5.1f}% sm={train_sm:.3f} sw={std_w:.2f} "
                f"| cln={ev_c['success_rate_pct']:5.1f}%(sm={ev_c['smoothness_rad_s2']:.3f}) "
                f"| s2r={ev_s['success_rate_pct']:5.1f}%(sm={ev_s['smoothness_rad_s2']:.3f}) "
                f"| vram={peak_vram_mib:5.1f}MiB | {elapsed_tot:5.1f}s{marker}",
                flush=True,
            )

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "args": vars(args),
            "seed": seed,
            "obs_dim": OBS_DIM,
            "act_dim": ACTION_DIM,
        },
        seed_dir / "ppo_v5_last.pt",
    )

    total_elapsed = time.perf_counter() - t_start
    peak_vram_final = float(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0))
    npz_bytes = export_npz.stat().st_size

    summary = {
        "seed": seed,
        "hardware": {
            "gpu_name": torch.cuda.get_device_name(0),
            "gpu_capability": f"{torch.cuda.get_device_capability(0)[0]}.{torch.cuda.get_device_capability(0)[1]}",
            "torch": torch.__version__,
            "cuda_version": torch.version.cuda,
        },
        "actor_params": actor_params,
        "total_params": total_params,
        "total_env_steps": global_step,
        "total_updates": num_updates,
        "train_wall_s": round(total_elapsed, 2),
        "throughput_env_steps_s": round(global_step / max(total_elapsed, 1e-6), 1),
        "peak_vram_mib": round(peak_vram_final, 2),
        "exported_npz": str(export_npz),
        "exported_npz_bytes": npz_bytes,
        "smooth_weights": smooth_kwargs,
        "best_eval": best_eval,
        "history": history,
    }
    (seed_dir / f"train_summary_v5_seed{seed}.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(
        f"[seed={seed} DONE] steps={global_step:,} wall={total_elapsed:.1f}s "
        f"throughput={summary['throughput_env_steps_s']:,.0f} step/s "
        f"vram={peak_vram_final:.1f} MiB npz={npz_bytes} B best={best_eval}",
        flush=True,
    )
    return summary


def _mean_std(vals: list[float]) -> dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "mean": round(float(np.mean(arr)), 4),
        "std": round(float(np.std(arr, ddof=1 if len(vals) > 1 else 0)), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="v5 3 种子平滑 Sim-to-Real PPO 训练")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 100, 2027])
    parser.add_argument("--num-envs", type=int, default=1024)
    parser.add_argument("--rollout-steps", type=int, default=32)
    parser.add_argument("--total-steps", type=int, default=13_762_560)  # 420 updates (12M–15M)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3.8e-4)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--clip-coef", type=float, default=0.20)
    parser.add_argument("--ent-coef", type=float, default=0.0030)
    parser.add_argument("--init-log-std", type=float, default=-0.50)
    parser.add_argument("--vf-coef", type=float, default=0.50)
    parser.add_argument("--max-grad-norm", type=float, default=0.50)
    parser.add_argument("--update-epochs", type=int, default=4)
    parser.add_argument("--minibatch-size", type=int, default=4096)
    parser.add_argument("--max-ep-steps", type=int, default=240)
    parser.add_argument("--eval-envs", type=int, default=256)
    parser.add_argument("--eval-every", type=int, default=25)
    parser.add_argument("--pool-refresh-every", type=int, default=10)
    # 轻量物理平滑奖励 + CAPS-T / CAPS-S 确定性策略平滑正则
    parser.add_argument("--w-aw-l1", type=float, default=0.020)
    parser.add_argument("--w-aw-l2", type=float, default=0.015)
    parser.add_argument("--w-av-l1", type=float, default=0.008)
    parser.add_argument("--w-av-l2", type=float, default=0.010)
    parser.add_argument("--w-jerk-w", type=float, default=0.012)
    parser.add_argument("--w-jerk-v", type=float, default=0.005)
    parser.add_argument("--w-act-rate", type=float, default=0.008)
    parser.add_argument("--w-w-reg", type=float, default=0.006)
    parser.add_argument("--caps-t-coef", type=float, default=0.022)
    parser.add_argument("--caps-s-coef", type=float, default=0.12)
    parser.add_argument("--caps-obs-noise", type=float, default=0.02)
    parser.add_argument("--collision-penalty", type=float, default=48.0)
    parser.add_argument("--goal-bonus", type=float, default=28.0)
    parser.add_argument("--out-dir", default="/data/lrq/isaac_sweeper_rl_v5")
    parser.add_argument("--export-best-npz", default="/data/lrq/isaac_sweeper_rl_v5/rl_ppo_weights_v5.npz")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("训练脚本要求 CUDA GPU（请设置 CUDA_VISIBLE_DEVICES=1）")

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    seed_summaries: list[dict[str, Any]] = []
    t0_all = time.perf_counter()

    for seed in args.seeds:
        seed_summaries.append(train_single_seed(int(seed), args, out_dir))

    # 汇总 3 种子均值 ± 标准差
    agg = {
        "throughput_env_steps_s": _mean_std([s["throughput_env_steps_s"] for s in seed_summaries]),
        "peak_vram_mib": _mean_std([s["peak_vram_mib"] for s in seed_summaries]),
        "train_wall_s": _mean_std([s["train_wall_s"] for s in seed_summaries]),
        "eval_clean_success_pct": _mean_std([s["best_eval"]["eval_clean"]["success_rate_pct"] for s in seed_summaries]),
        "eval_clean_collision_pct": _mean_std([s["best_eval"]["eval_clean"]["collision_rate_pct"] for s in seed_summaries]),
        "eval_clean_smoothness_rad_s2": _mean_std([s["best_eval"]["eval_clean"]["smoothness_rad_s2"] for s in seed_summaries]),
        "eval_clean_min_clr_m": _mean_std([s["best_eval"]["eval_clean"]["mean_min_clr_m"] for s in seed_summaries]),
        "eval_s2r_success_pct": _mean_std([s["best_eval"]["eval_sim2real"]["success_rate_pct"] for s in seed_summaries]),
        "eval_s2r_collision_pct": _mean_std([s["best_eval"]["eval_sim2real"]["collision_rate_pct"] for s in seed_summaries]),
        "eval_s2r_smoothness_rad_s2": _mean_std([s["best_eval"]["eval_sim2real"]["smoothness_rad_s2"] for s in seed_summaries]),
        "eval_s2r_min_clr_m": _mean_std([s["best_eval"]["eval_sim2real"]["mean_min_clr_m"] for s in seed_summaries]),
        "combined_score": _mean_std([s["best_eval"]["combined_score"] for s in seed_summaries]),
    }

    best_seed_sum = max(seed_summaries, key=lambda s: s["best_eval"]["combined_score"])
    best_src = pathlib.Path(best_seed_sum["exported_npz"])
    best_dst = pathlib.Path(args.export_best_npz)
    best_dst.parent.mkdir(parents=True, exist_ok=True)
    best_dst.write_bytes(best_src.read_bytes())

    total_wall = time.perf_counter() - t0_all
    summary_all = {
        "hardware": seed_summaries[0]["hardware"],
        "args": vars(args),
        "total_wall_s": round(total_wall, 2),
        "best_seed": best_seed_sum["seed"],
        "exported_best_npz": str(best_dst),
        "exported_best_npz_bytes": best_dst.stat().st_size,
        "aggregate_mean_std": agg,
        "seeds": seed_summaries,
    }
    (out_dir / "train_summary_v5_3seed.json").write_text(
        json.dumps(summary_all, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"\n=== 3 种子汇总完成（总耗时 {total_wall:.1f}s，最佳种子 seed={best_seed_sum['seed']}） ===", flush=True)
    print(json.dumps(agg, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
