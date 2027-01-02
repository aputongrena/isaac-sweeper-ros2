"""v6 RTX 5090 BF16 混合精度多模态端到端导航 PPO 训练脚本。

核心特性：
1. 跨模态 Actor-Critic：
   - 局部 `32×32×2` 旋转对齐栅格 CNN 分支（3 层 Strided Conv2D + GlobalAvgPool + 左右极性差）；
   - `46` 维几何与运动状态 MLP 分支（36 线激光 + 目标相对位姿 + 当前 `(v, w)`）；
   - 特征拼接融合输出平滑差速轮速度 `(v, w)`（严格保持 `v_min=0.0`）。
2. 开启 RTX 5090 Blackwell 张量核心 `torch.amp.autocast('cuda', dtype=torch.bfloat16)`，
   内置 `--bench-amp` 实测 BF16 vs FP32 吞吐、显存与单拍/批量推理耗时对比。
3. 抗激光遮挡 Sim-to-Real 域随机化：
   - 激光测距高斯噪声 `0.02–0.05 m`、随机丢点 `5%–25%`、35% 回合随机 `30°–90°` 连续扇区盲区；
   - 轮速打滑偏差 `±10%–15%`、控制延迟 `0–2` 拍、行人速度观测噪声 `0.03–0.08 m/s`；
   - 局部栅格通道 1 为纯因果恒速外推轨迹热力图（绝不偷看未来轨迹、绝不泄漏 8 个基准坐标）。
4. 沿用经 v5 验证的 **CAPS-T/S** 确定性平滑正则 + 温和物理平滑奖励。
5. 所有 `.pt` 权重与日志仅存放于 `--out-dir`（`/data/lrq/isaac_sweeper_rl_v6/`），
   仅导出 `< 800 KB` 的纯 NumPy `.npz` 推理权重。
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import pathlib
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SRC_DIR = pathlib.Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from multimodal_nav_policy import (  # noqa: E402
    CNN_FEAT_DIM,
    CNN_OUT_CHANNELS,
    GRID_CHANNELS,
    GRID_LOCAL_X_NP,
    GRID_LOCAL_Y_NP,
    GRID_PRED_TIMES,
    GRID_PRED_WEIGHTS,
    GRID_SIZE,
    MAX_WEIGHTS_V6_BYTES,
    VEC_OBS_DIM,
)
from rl_ppo_policy import (  # noqa: E402
    ACTION_DIM,
    MAX_ACCEL_V,
    MAX_ACCEL_W,
    MAX_DECEL_V,
    MAX_LIDAR_RANGE,
    N_RAYS,
    PED_SENSOR_RANGE,
    ROBOT_RADIUS,
    V_MAX,
    V_MIN,
    W_MAX,
)
from train_ppo_v5 import GPUDynamicAvoidEnvV5  # noqa: E402


def _ortho_init(layer: nn.Module, gain: float = math.sqrt(2.0)) -> nn.Module:
    if isinstance(layer, (nn.Linear, nn.Conv2d)):
        nn.init.orthogonal_(layer.weight, gain=gain)
        if layer.bias is not None:
            nn.init.constant_(layer.bias, 0.0)
    return layer


class MultimodalActorCritic(nn.Module):
    """3 层 Strided Conv2D + GlobalAvgPool 融合 46 维激光/运动向量 MLP 的 Actor-Critic。"""

    def __init__(self, hidden: int = 128, c_out: int = CNN_OUT_CHANNELS) -> None:
        super().__init__()
        # Actor 分支 1：局部 32×32 双通道 CNN（2 -> 16 -> 32 -> 48）
        self.conv1 = _ortho_init(nn.Conv2d(GRID_CHANNELS, 16, kernel_size=3, stride=2, padding=1))
        self.conv2 = _ortho_init(nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1))
        self.conv3 = _ortho_init(nn.Conv2d(32, c_out, kernel_size=3, stride=2, padding=1))

        # Actor 分支 2：几何与运动向量 MLP（46 -> 96 -> 64）
        self.vec0 = _ortho_init(nn.Linear(VEC_OBS_DIM, 96))
        self.vec1 = _ortho_init(nn.Linear(96, 64))

        # Actor 融合头（[96 CNN + 64 MLP] = 160 -> hidden -> 2）
        self.fuse0 = _ortho_init(nn.Linear(c_out * 2 + 64, hidden))
        self.head = _ortho_init(nn.Linear(hidden, ACTION_DIM), gain=0.05)
        self.log_std = nn.Parameter(torch.full((ACTION_DIM,), -0.50))

        # Critic 独立编码器（训练专用，不导出到 .npz）
        self.c_conv1 = _ortho_init(nn.Conv2d(GRID_CHANNELS, 16, kernel_size=3, stride=2, padding=1))
        self.c_conv2 = _ortho_init(nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1))
        self.c_conv3 = _ortho_init(nn.Conv2d(32, 32, kernel_size=3, stride=2, padding=1))
        self.c_mlp = nn.Sequential(
            _ortho_init(nn.Linear(64 + VEC_OBS_DIM, 256)),
            nn.Tanh(),
            _ortho_init(nn.Linear(256, 256)),
            nn.Tanh(),
            _ortho_init(nn.Linear(256, 1), gain=1.0),
        )

    def encode_grid(self, grid: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.conv1(grid))
        h = F.relu(self.conv2(h))
        h = F.relu(self.conv3(h))  # [B, C, 4, 4]
        gap = h.mean(dim=(2, 3))
        mid = h.shape[3] // 2
        lr_diff = h[:, :, :, mid:].mean(dim=(2, 3)) - h[:, :, :, :mid].mean(dim=(2, 3))
        return torch.cat([gap, lr_diff], dim=-1)

    def actor_mean(self, grid: torch.Tensor, vec: torch.Tensor) -> torch.Tensor:
        cnn_f = self.encode_grid(grid)
        v = torch.tanh(self.vec0(vec))
        v = torch.tanh(self.vec1(v))
        f = torch.tanh(self.fuse0(torch.cat([cnn_f, v], dim=-1)))
        return self.head(f)

    def get_value(self, grid: torch.Tensor, vec: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.c_conv1(grid))
        h = F.relu(self.c_conv2(h))
        h = F.relu(self.c_conv3(h))
        gap = h.mean(dim=(2, 3))
        mid = h.shape[3] // 2
        lr_diff = h[:, :, :, mid:].mean(dim=(2, 3)) - h[:, :, :, :mid].mean(dim=(2, 3))
        return self.c_mlp(torch.cat([gap, lr_diff, vec], dim=-1)).squeeze(-1)

    def get_action_and_value(
        self,
        grid: torch.Tensor,
        vec: torch.Tensor,
        action: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mean = self.actor_mean(grid, vec).float()
        std = torch.exp(torch.clamp(self.log_std.float(), -2.5, 0.6))
        dist = torch.distributions.Normal(mean, std)
        if action is None:
            action = dist.sample()
        else:
            action = action.float()
        log_prob = dist.log_prob(action).sum(dim=-1)
        log_det = (2.0 * (math.log(2.0) - action - F.softplus(-2.0 * action))).sum(dim=-1)
        log_prob = log_prob - log_det
        entropy = dist.entropy().sum(dim=-1)
        value = self.get_value(grid, vec).float()
        return action, log_prob, entropy, value


def export_v6_actor_to_npz(model: MultimodalActorCritic, out_path: pathlib.Path, meta: dict[str, Any]) -> int:
    """仅导出轻量化多模态 Actor 权重到纯 NumPy `.npz` 并强制校验 < 800 KB。"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "conv1_w": model.conv1.weight.detach().cpu().float().numpy(),
        "conv1_b": model.conv1.bias.detach().cpu().float().numpy(),
        "conv2_w": model.conv2.weight.detach().cpu().float().numpy(),
        "conv2_b": model.conv2.bias.detach().cpu().float().numpy(),
        "conv3_w": model.conv3.weight.detach().cpu().float().numpy(),
        "conv3_b": model.conv3.bias.detach().cpu().float().numpy(),
        "vec0_w": model.vec0.weight.detach().cpu().float().numpy(),
        "vec0_b": model.vec0.bias.detach().cpu().float().numpy(),
        "vec1_w": model.vec1.weight.detach().cpu().float().numpy(),
        "vec1_b": model.vec1.bias.detach().cpu().float().numpy(),
        "fuse0_w": model.fuse0.weight.detach().cpu().float().numpy(),
        "fuse0_b": model.fuse0.bias.detach().cpu().float().numpy(),
        "head_w": model.head.weight.detach().cpu().float().numpy(),
        "head_b": model.head.bias.detach().cpu().float().numpy(),
        "meta_json": np.asarray(json.dumps(meta, ensure_ascii=False)),
    }
    np.savez_compressed(out_path, **payload)
    size_bytes = out_path.stat().st_size
    if size_bytes >= MAX_WEIGHTS_V6_BYTES:
        raise RuntimeError(f"v6 导出权重超出 <800 KB 红线：{size_bytes} B ({out_path})")
    return size_bytes


class GPUMultimodalEnvV6(GPUDynamicAvoidEnvV5):
    """在 v5 Sim-to-Real 并行环境上输出 `(grid [B,2,32,32], vec [B,46])` 并支持激光扇区遮挡。"""

    def __init__(
        self,
        num_envs: int = 1024,
        *,
        device: str = "cuda:0",
        max_steps: int = 240,
        seed: int = 42,
        eval_mode: bool = False,
        sim2real_mode: str = "random",  # "random" | "clean" | "harsh_occ"
        occlusion_prob: float = 0.35,
    ) -> None:
        self.occlusion_prob = float(occlusion_prob)
        super().__init__(
            num_envs=num_envs,
            device=device,
            max_steps=max_steps,
            seed=seed,
            eval_mode=eval_mode,
            sim2real_mode=sim2real_mode if sim2real_mode != "harsh_occ" else "harsh",
        )
        self._mm_mode = str(sim2real_mode)
        self.local_x = torch.from_numpy(GRID_LOCAL_X_NP).to(self.device)  # [32, 32]
        self.local_y = torch.from_numpy(GRID_LOCAL_Y_NP).to(self.device)  # [32, 32]
        self.pred_times = GRID_PRED_TIMES
        self.pred_weights = GRID_PRED_WEIGHTS
        self.ray_ids = torch.arange(N_RAYS, device=self.device)[None, :]  # [1, 36]
        self.occ_active = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self.occ_start = torch.zeros(self.num_envs, device=self.device, dtype=torch.int64)
        self.occ_width = torch.zeros(self.num_envs, device=self.device, dtype=torch.int64)
        self._sample_occlusion(torch.arange(self.num_envs, device=self.device, dtype=torch.int64))

    def _sample_occlusion(self, env_ids: torch.Tensor) -> None:
        n = int(env_ids.numel())
        if n == 0 or not hasattr(self, "occ_active"):
            return
        gen = self.torch_gen
        dev = self.device
        if self._mm_mode == "clean":
            self.occ_active[env_ids] = False
        elif self._mm_mode == "harsh_occ":
            # 严苛遮挡验证：50% 环境叠加连续 60° 扇区（6 线）激光盲区
            self.occ_active[env_ids] = torch.rand(n, generator=gen, device=dev) < 0.50
            self.occ_start[env_ids] = torch.randint(0, N_RAYS, (n,), generator=gen, device=dev)
            self.occ_width[env_ids] = 6
        else:
            # 训练域随机化：部分环境随机 30°–90°（3–9 线）激光连续遮挡，逼迫 CNN 分支扛大梁
            self.occ_active[env_ids] = torch.rand(n, generator=gen, device=dev) < self.occlusion_prob
            self.occ_start[env_ids] = torch.randint(0, N_RAYS, (n,), generator=gen, device=dev)
            self.occ_width[env_ids] = torch.randint(3, 10, (n,), generator=gen, device=dev)
            # 同步略微增强随机丢点至 5%–25%
            dp_extra = 0.05 + 0.20 * torch.rand(n, generator=gen, device=dev)
            self.lidar_dropout_prob[env_ids] = torch.where(
                self.lidar_noise_std[env_ids] > 0.0, dp_extra, torch.zeros_like(dp_extra)
            )

    def reset_envs(self, env_ids: torch.Tensor) -> None:
        super().reset_envs(env_ids)
        if hasattr(self, "occ_active"):
            self._sample_occlusion(env_ids)

    def _build_egocentric_grids(
        self,
        ped_x: torch.Tensor,
        ped_y: torch.Tensor,
        ped_vx: torch.Tensor,
        ped_vy: torch.Tensor,
    ) -> torch.Tensor:
        """GPU 向量化构建 [B, 2, 32, 32] 旋转对齐双通道局部栅格（严格对齐纯 NumPy 版）。"""
        b = self.num_envs
        rx = self.pose[:, 0][:, None, None]
        ry = self.pose[:, 1][:, None, None]
        yaw = self.pose[:, 2]
        cy = torch.cos(yaw)[:, None, None]
        sy = torch.sin(yaw)[:, None, None]
        lx = self.local_x[None, :, :]
        ly = self.local_y[None, :, :]
        wx = rx + cy * lx - sy * ly  # [B, 32, 32]
        wy = ry + sy * lx + cy * ly

        ch_static = torch.zeros((b, GRID_SIZE, GRID_SIZE), device=self.device, dtype=torch.float32)
        inv_band = 1.0 / 0.25
        r_half = 0.5 * float(ROBOT_RADIUS)

        # 通道 0：循环 12 个静态 AABB（L2 缓存极友好，低显存峰值）
        for i in range(self.boxes.shape[1]):
            bx0 = self.boxes[:, i, 0][:, None, None]
            bx1 = self.boxes[:, i, 1][:, None, None]
            by0 = self.boxes[:, i, 2][:, None, None]
            by1 = self.boxes[:, i, 3][:, None, None]
            dx = torch.clamp(torch.maximum(bx0 - wx, wx - bx1), min=0.0)
            dy = torch.clamp(torch.maximum(by0 - wy, wy - by1), min=0.0)
            dist = torch.hypot(dx, dy) - r_half
            occ = torch.clamp(1.0 - torch.clamp(dist, min=0.0) * inv_band, 0.0, 1.0)
            ch_static = torch.maximum(ch_static, occ)

        # 通道 1：动态行人因果恒速预测热力图（模拟跟踪器微弱速度噪声）
        ch_dyn = torch.zeros((b, GRID_SIZE, GRID_SIZE), device=self.device, dtype=torch.float32)
        if self._mm_mode != "clean":
            p_std = self.ped_vel_noise_std[:, None] * 0.65
            n_vx = ped_vx + torch.randn(ped_vx.shape, generator=self.torch_gen, device=self.device) * p_std
            n_vy = ped_vy + torch.randn(ped_vy.shape, generator=self.torch_gen, device=self.device) * p_std
        else:
            n_vx, n_vy = ped_vx, ped_vy

        for k in range(self.ped_active.shape[1]):
            act = self.ped_active[:, k]
            ox = ped_x[:, k][:, None, None]
            oy = ped_y[:, k][:, None, None]
            vx = n_vx[:, k][:, None, None]
            vy = n_vy[:, k][:, None, None]
            rad = self.ped_radius[:, k][:, None, None]
            dist_rob = torch.hypot(ox - rx, oy - ry)
            valid = act[:, None, None] & (dist_rob <= float(PED_SENSOR_RANGE) + 1.0)
            sigma = rad + 0.16
            inv_2sig2 = 1.0 / (2.0 * sigma * sigma)
            for dt_p, w_p in zip(self.pred_times, self.pred_weights):
                px = ox + vx * float(dt_p)
                py = oy + vy * float(dt_p)
                d2 = (wx - px) ** 2 + (wy - py) ** 2
                heat = float(w_p) * torch.exp(-d2 * inv_2sig2)
                heat = torch.where(valid, heat, torch.zeros_like(heat))
                ch_dyn = torch.maximum(ch_dyn, heat)

        return torch.stack([ch_static, torch.clamp(ch_dyn, 0.0, 1.0)], dim=1)

    def get_multimodal_obs(self) -> tuple[torch.Tensor, torch.Tensor]:
        """返回 (grid [B,2,32,32], vec [B,46])，并对激光分支叠加噪声/丢点/连续扇区遮挡。"""
        base_obs = super().get_observations()  # [B, 64] 已含激光噪声与随机丢点
        lidar = base_obs[:, :N_RAYS]
        if self._mm_mode != "clean":
            # 连续扇区遮挡（将 [start, start+width) mod 36 置为 MAX_LIDAR_RANGE=1.0）
            rel = torch.remainder(self.ray_ids - self.occ_start[:, None], N_RAYS)
            in_sector = self.occ_active[:, None] & (rel < self.occ_width[:, None])
            lidar = torch.where(in_sector, torch.ones_like(lidar), lidar)

        vec = torch.cat(
            [
                lidar,                 # 36
                base_obs[:, 36:44],    # 8 (near 3 + far 2 + goal 3)
                base_obs[:, 62:64],    # 2 (cur_v, cur_w)
            ],
            dim=-1,
        )  # [B, 46]

        ped_x, ped_y, ped_vx, ped_vy = self._dynamic_states(self.sim_time)
        grid = self._build_egocentric_grids(ped_x, ped_y, ped_vx, ped_vy)
        return grid, vec

    def step_mm(
        self, raw_action: torch.Tensor
    ) -> tuple[tuple[torch.Tensor, torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
        _, rew, term, trunc, info = super().step(raw_action)
        return self.get_multimodal_obs(), rew, term, trunc, info


@torch.no_grad()
def evaluate_v6(
    model: MultimodalActorCritic,
    eval_env: GPUMultimodalEnvV6,
    *,
    use_bf16: bool = True,
    max_eval_steps: int = 240,
) -> dict[str, float]:
    model.eval()
    eval_env.reset_envs(torch.arange(eval_env.num_envs, device=eval_env.device))
    active = torch.ones(eval_env.num_envs, device=eval_env.device, dtype=torch.bool)
    safe_cnt = coll_cnt = to_cnt = done_total = 0
    ret_sum = len_sum = clr_sum = sm_sum = 0.0
    amp_ctx = (
        torch.amp.autocast("cuda", dtype=torch.bfloat16)
        if use_bf16
        else contextlib.nullcontext()
    )

    for _ in range(max_eval_steps):
        if not bool(torch.any(active).item()):
            break
        grid, vec = eval_env.get_multimodal_obs()
        with amp_ctx:
            raw_mu = model.actor_mean(grid, vec).float()
        _, _, term, trunc, _ = eval_env.step_mm(raw_mu)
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


def benchmark_bf16_vs_fp32(device: torch.device, batch_size: int = 4096, iters: int = 120) -> dict[str, Any]:
    """在 RTX 5090 GPU 1 上公平实测 BF16 vs FP32 前反向训练步吞吐与显存峰值。"""
    results: dict[str, Any] = {}
    for prec in ("fp32", "bf16"):
        model = MultimodalActorCritic(hidden=128).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=3e-4)
        grid = torch.randn((batch_size, GRID_CHANNELS, GRID_SIZE, GRID_SIZE), device=device, dtype=torch.float32)
        vec = torch.randn((batch_size, VEC_OBS_DIM), device=device, dtype=torch.float32)
        act = torch.randn((batch_size, ACTION_DIM), device=device, dtype=torch.float32)
        adv = torch.randn(batch_size, device=device, dtype=torch.float32)
        ret = torch.randn(batch_size, device=device, dtype=torch.float32)
        amp_ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if prec == "bf16" else contextlib.nullcontext()

        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        for _ in range(15):
            with amp_ctx:
                _, logp, ent, val = model.get_action_and_value(grid, vec, act)
                loss = -(adv * logp).mean() - 0.003 * ent.mean() + 0.5 * ((val - ret) ** 2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        torch.cuda.synchronize(device)

        s_ev = torch.cuda.Event(enable_timing=True)
        e_ev = torch.cuda.Event(enable_timing=True)
        times_ms: list[float] = []
        for _ in range(iters):
            s_ev.record()
            with amp_ctx:
                _, logp, ent, val = model.get_action_and_value(grid, vec, act)
                loss = -(adv * logp).mean() - 0.003 * ent.mean() + 0.5 * ((val - ret) ** 2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            e_ev.record()
            torch.cuda.synchronize(device)
            times_ms.append(float(s_ev.elapsed_time(e_ev)))

        peak_mib = float(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0))
        mean_ms = float(np.mean(times_ms))
        results[prec] = {
            "batch_size": batch_size,
            "mean_step_ms": round(mean_ms, 4),
            "p95_step_ms": round(float(np.percentile(times_ms, 95)), 4),
            "samples_per_s": round(batch_size * 1000.0 / max(mean_ms, 1e-6), 0),
            "peak_vram_mib": round(peak_mib, 2),
        }
        del model, opt, grid, vec, act, adv, ret
    speedup = results["fp32"]["mean_step_ms"] / max(results["bf16"]["mean_step_ms"], 1e-6)
    vram_save_pct = 100.0 * (1.0 - results["bf16"]["peak_vram_mib"] / max(results["fp32"]["peak_vram_mib"], 1e-6))
    results["bf16_speedup_vs_fp32"] = round(speedup, 3)
    results["bf16_vram_saving_pct"] = round(vram_save_pct, 2)
    print(
        f"[AMP bench B={batch_size}] FP32={results['fp32']['mean_step_ms']:.3f}ms ({results['fp32']['samples_per_s']:,.0f}/s, {results['fp32']['peak_vram_mib']:.1f}MiB) "
        f"| BF16={results['bf16']['mean_step_ms']:.3f}ms ({results['bf16']['samples_per_s']:,.0f}/s, {results['bf16']['peak_vram_mib']:.1f}MiB) "
        f"| speedup={speedup:.2f}x vram_save={vram_save_pct:.1f}%",
        flush=True,
    )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="v6 RTX 5090 BF16 多模态端到端 PPO 训练")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-envs", type=int, default=1024)
    parser.add_argument("--rollout-steps", type=int, default=24)
    parser.add_argument("--total-steps", type=int, default=11_796_480)  # 480 updates (10M–15M)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3.4e-4)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--clip-coef", type=float, default=0.20)
    parser.add_argument("--ent-coef", type=float, default=0.0030)
    parser.add_argument("--vf-coef", type=float, default=0.50)
    parser.add_argument("--max-grad-norm", type=float, default=0.50)
    parser.add_argument("--update-epochs", type=int, default=4)
    parser.add_argument("--minibatch-size", type=int, default=2048)
    parser.add_argument("--max-ep-steps", type=int, default=240)
    parser.add_argument("--eval-envs", type=int, default=256)
    parser.add_argument("--eval-every", type=int, default=30)
    parser.add_argument("--pool-refresh-every", type=int, default=12)
    parser.add_argument("--precision", choices=["bf16", "fp32"], default="bf16")
    parser.add_argument("--caps-t-coef", type=float, default=0.022)
    parser.add_argument("--caps-s-coef", type=float, default=0.10)
    parser.add_argument("--out-dir", default="/data/lrq/isaac_sweeper_rl_v6")
    parser.add_argument("--export-npz", default="/data/lrq/isaac_sweeper_rl_v6/multimodal_weights_v6.npz")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("训练脚本要求 CUDA GPU（请设置 CUDA_VISIBLE_DEVICES=1）")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda:0")
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    export_npz = pathlib.Path(args.export_npz)
    use_bf16 = args.precision == "bf16"
    amp_ctx_fn = (
        (lambda: torch.amp.autocast("cuda", dtype=torch.bfloat16))
        if use_bf16
        else contextlib.nullcontext
    )

    print(
        f"[v6 init] device={torch.cuda.get_device_name(0)} prec={args.precision} "
        f"B={args.num_envs} T={args.rollout_steps} total_steps={args.total_steps:,}",
        flush=True,
    )

    # 先实测 BF16 vs FP32 算子训练步吞吐与显存峰值
    amp_bench = benchmark_bf16_vs_fp32(device, batch_size=4096, iters=120)

    env = GPUMultimodalEnvV6(
        num_envs=args.num_envs,
        device="cuda:0",
        max_steps=args.max_ep_steps,
        seed=args.seed,
        eval_mode=False,
        sim2real_mode="random",
    )
    eval_clean_env = GPUMultimodalEnvV6(
        num_envs=args.eval_envs,
        device="cuda:0",
        max_steps=args.max_ep_steps,
        seed=args.seed + 9999,
        eval_mode=True,
        sim2real_mode="clean",
    )
    eval_occ_env = GPUMultimodalEnvV6(
        num_envs=args.eval_envs,
        device="cuda:0",
        max_steps=args.max_ep_steps,
        seed=args.seed + 19999,
        eval_mode=True,
        sim2real_mode="harsh_occ",
    )

    model = MultimodalActorCritic(hidden=args.hidden).to(device)
    actor_params = sum(
        p.numel()
        for name, p in model.named_parameters()
        if not name.startswith("c_") and name != "log_std"
    )
    total_params = sum(p.numel() for p in model.parameters())
    print(f"[v6 model] actor_params={actor_params:,} total_params={total_params:,}", flush=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, eps=1e-5)

    b = args.num_envs
    t_n = args.rollout_steps
    batch_size = b * t_n
    num_updates = max(1, args.total_steps // batch_size)

    buf_dtype = torch.bfloat16 if use_bf16 else torch.float32
    grid_buf = torch.zeros((t_n, b, GRID_CHANNELS, GRID_SIZE, GRID_SIZE), device=device, dtype=buf_dtype)
    next_grid_buf = torch.zeros((t_n, b, GRID_CHANNELS, GRID_SIZE, GRID_SIZE), device=device, dtype=buf_dtype)
    vec_buf = torch.zeros((t_n, b, VEC_OBS_DIM), device=device, dtype=torch.float32)
    next_vec_buf = torch.zeros((t_n, b, VEC_OBS_DIM), device=device, dtype=torch.float32)
    act_buf = torch.zeros((t_n, b, ACTION_DIM), device=device, dtype=torch.float32)
    logp_buf = torch.zeros((t_n, b), device=device, dtype=torch.float32)
    rew_buf = torch.zeros((t_n, b), device=device, dtype=torch.float32)
    term_buf = torch.zeros((t_n, b), device=device, dtype=torch.float32)
    trunc_buf = torch.zeros((t_n, b), device=device, dtype=torch.float32)
    val_buf = torch.zeros((t_n, b), device=device, dtype=torch.float32)

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    next_grid, next_vec = env.get_multimodal_obs()
    global_step = 0
    best_score = -1e9
    best_eval: dict[str, Any] = {}
    history: list[dict[str, Any]] = []
    t_start = time.perf_counter()
    win_done = win_safe = win_coll = 0
    win_ret = win_sm = 0.0

    for update in range(1, num_updates + 1):
        frac = 1.0 - (update - 1) / float(num_updates)
        optimizer.param_groups[0]["lr"] = args.lr * max(0.06, frac)
        cur_ent_coef = args.ent_coef * max(0.15, frac)

        if update > 1 and update % args.pool_refresh_every == 0:
            env.refresh_pool_slice(count=512)

        for step in range(t_n):
            global_step += b
            grid_buf[step] = next_grid.to(buf_dtype)
            vec_buf[step] = next_vec
            with torch.no_grad(), amp_ctx_fn():
                act, logp, _, val = model.get_action_and_value(next_grid, next_vec)
            act_buf[step] = act
            logp_buf[step] = logp
            val_buf[step] = val

            (next_grid, next_vec), rew, term, trunc, info = env.step_mm(act)
            next_grid_buf[step] = next_grid.to(buf_dtype)
            next_vec_buf[step] = next_vec
            rew_buf[step] = rew
            term_buf[step] = term.float()
            trunc_buf[step] = trunc.float()

            dc = info["done_count"]
            if dc > 0:
                win_done += dc
                win_safe += info["safe_reached"]
                win_coll += info["collided"]
                win_ret += info["mean_return"] * dc
                win_sm += info["mean_smooth"] * dc

        with torch.no_grad(), amp_ctx_fn():
            next_val = model.get_value(next_grid, next_vec).float()
        with torch.no_grad():
            advantages = torch.zeros_like(rew_buf)
            last_gae = torch.zeros(b, device=device, dtype=torch.float32)
            for step in reversed(range(t_n)):
                nv = next_val if step == t_n - 1 else val_buf[step + 1]
                non_term = 1.0 - term_buf[step]
                not_done = 1.0 - torch.clamp(term_buf[step] + trunc_buf[step], 0.0, 1.0)
                delta = rew_buf[step] + args.gamma * nv * non_term - val_buf[step]
                last_gae = delta + args.gamma * args.gae_lambda * not_done * last_gae
                advantages[step] = last_gae
            returns = advantages + val_buf

        b_grid = grid_buf.reshape(batch_size, GRID_CHANNELS, GRID_SIZE, GRID_SIZE)
        b_ngrid = next_grid_buf.reshape(batch_size, GRID_CHANNELS, GRID_SIZE, GRID_SIZE)
        b_vec = vec_buf.reshape(batch_size, VEC_OBS_DIM)
        b_nvec = next_vec_buf.reshape(batch_size, VEC_OBS_DIM)
        b_nd = (1.0 - torch.clamp(term_buf + trunc_buf, 0.0, 1.0)).reshape(batch_size)
        b_act = act_buf.reshape(batch_size, ACTION_DIM)
        b_logp = logp_buf.reshape(batch_size)
        b_adv = advantages.reshape(batch_size)
        b_ret = returns.reshape(batch_size)
        b_val = val_buf.reshape(batch_size)

        pg_losses: list[float] = []
        vf_losses: list[float] = []
        inds = torch.arange(batch_size, device=device)

        for _ in range(args.update_epochs):
            perm = inds[torch.randperm(batch_size, device=device)]
            for start in range(0, batch_size, args.minibatch_size):
                mb = perm[start : start + args.minibatch_size]
                mg = b_grid[mb].float()
                mv = b_vec[mb]
                with amp_ctx_fn():
                    _, new_logp, ent, new_val = model.get_action_and_value(mg, mv, b_act[mb])
                    log_ratio = torch.clamp(new_logp - b_logp[mb], -15.0, 15.0)
                    ratio = torch.exp(log_ratio)
                    mb_adv = b_adv[mb]
                    mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)
                    pg_loss = torch.max(
                        -mb_adv * ratio,
                        -mb_adv * torch.clamp(ratio, 1.0 - args.clip_coef, 1.0 + args.clip_coef),
                    ).mean()
                    v_clipped = b_val[mb] + torch.clamp(new_val - b_val[mb], -args.clip_coef, args.clip_coef)
                    vf_loss = 0.5 * torch.max((new_val - b_ret[mb]) ** 2, (v_clipped - b_ret[mb]) ** 2).mean()

                    caps_loss = torch.zeros((), device=device)
                    if args.caps_t_coef > 0.0 or args.caps_s_coef > 0.0:
                        mu_t = torch.tanh(torch.clamp(model.actor_mean(mg, mv).float(), -12.0, 12.0))
                        v_t = 0.5 * (mu_t[:, 0] + 1.0) * float(V_MAX - V_MIN)
                        w_t = mu_t[:, 1] * float(W_MAX)
                        if args.caps_t_coef > 0.0:
                            mu_n = torch.tanh(torch.clamp(model.actor_mean(b_ngrid[mb].float(), b_nvec[mb]).float(), -12.0, 12.0))
                            v_n = 0.5 * (mu_n[:, 0] + 1.0) * float(V_MAX - V_MIN)
                            w_n = mu_n[:, 1] * float(W_MAX)
                            nd_m = b_nd[mb]
                            l_t = torch.sum((((w_n - w_t) / 0.10) ** 2 + 0.20 * ((v_n - v_t) / 0.10) ** 2) * nd_m) / torch.clamp(torch.sum(nd_m), min=1.0)
                            caps_loss = caps_loss + args.caps_t_coef * l_t
                        if args.caps_s_coef > 0.0:
                            mv_p = mv + torch.randn_like(mv) * 0.025
                            mu_p = torch.tanh(torch.clamp(model.actor_mean(mg, mv_p).float(), -12.0, 12.0))
                            v_p = 0.5 * (mu_p[:, 0] + 1.0) * float(V_MAX - V_MIN)
                            w_p = mu_p[:, 1] * float(W_MAX)
                            l_s = torch.mean(((w_p - w_t) / float(W_MAX)) ** 2 + 0.25 * ((v_p - v_t) / float(V_MAX)) ** 2)
                            caps_loss = caps_loss + args.caps_s_coef * l_s

                    loss = pg_loss - cur_ent_coef * ent.mean() + args.vf_coef * vf_loss + caps_loss

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                optimizer.step()
                pg_losses.append(float(pg_loss.item()))
                vf_losses.append(float(vf_loss.item()))

        torch.cuda.synchronize(device)
        elapsed_tot = time.perf_counter() - t_start
        fps_tot = global_step / max(elapsed_tot, 1e-6)
        peak_vram_mib = float(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0))

        if (update == 1) or (update % args.eval_every == 0) or (update == num_updates):
            ev_c = evaluate_v6(model, eval_clean_env, use_bf16=use_bf16, max_eval_steps=args.max_ep_steps)
            ev_o = evaluate_v6(model, eval_occ_env, use_bf16=use_bf16, max_eval_steps=args.max_ep_steps)
            tr_sr = round(100.0 * win_safe / max(1, win_done), 2) if win_done else 0.0
            tr_sm = round(win_sm / max(1, win_done), 4) if win_done else 0.0
            rec = {
                "update": update,
                "env_steps": global_step,
                "elapsed_s": round(elapsed_tot, 2),
                "fps_overall": round(fps_tot, 1),
                "peak_vram_mib": round(peak_vram_mib, 2),
                "train_success_pct": tr_sr,
                "train_smoothness_rad_s2": tr_sm,
                "pg_loss": round(float(np.mean(pg_losses)), 5),
                "vf_loss": round(float(np.mean(vf_losses)), 5),
                "eval_clean": ev_c,
                "eval_occ_s2r": ev_o,
            }
            history.append(rec)
            win_done = win_safe = win_coll = 0
            win_ret = win_sm = 0.0

            comb_sr = 0.45 * ev_c["success_rate_pct"] + 0.55 * ev_o["success_rate_pct"]
            comb_col = 0.45 * ev_c["collision_rate_pct"] + 0.55 * ev_o["collision_rate_pct"]
            comb_sm = 0.45 * ev_c["smoothness_rad_s2"] + 0.55 * ev_o["smoothness_rad_s2"]
            score = comb_sr - 0.35 * comb_col - 5.0 * max(0.0, comb_sm - 0.50)
            marker = ""
            if score >= best_score:
                best_score = score
                best_eval = {
                    "update": update,
                    "env_steps": global_step,
                    "combined_score": round(score, 3),
                    "eval_clean": ev_c,
                    "eval_occ_s2r": ev_o,
                }
                torch.save(
                    {
                        "model_state_dict": model.state_dict(),
                        "args": vars(args),
                        "best_eval": best_eval,
                    },
                    out_dir / "multimodal_v6_best.pt",
                )
                export_v6_actor_to_npz(
                    model,
                    export_npz,
                    {
                        "version": "v6",
                        "precision": args.precision,
                        "env_steps": global_step,
                        "update": update,
                        "actor_params": actor_params,
                        "eval_clean": ev_c,
                        "eval_occ_s2r": ev_o,
                    },
                )
                marker = " *BEST*"
            print(
                f"[v6 u{update:3d}/{num_updates}] steps={global_step:10,d} | {fps_tot:7,.0f} step/s "
                f"| tr={tr_sr:5.1f}% | cln={ev_c['success_rate_pct']:5.1f}%(sm={ev_c['smoothness_rad_s2']:.3f}) "
                f"| occ={ev_o['success_rate_pct']:5.1f}%(sm={ev_o['smoothness_rad_s2']:.3f}) "
                f"| vram={peak_vram_mib:6.1f}MiB | {elapsed_tot:5.1f}s{marker}",
                flush=True,
            )

    torch.save({"model_state_dict": model.state_dict(), "args": vars(args)}, out_dir / "multimodal_v6_last.pt")
    total_wall = time.perf_counter() - t_start
    summary = {
        "hardware": {
            "gpu_name": torch.cuda.get_device_name(0),
            "gpu_capability": f"{torch.cuda.get_device_capability(0)[0]}.{torch.cuda.get_device_capability(0)[1]}",
            "torch": torch.__version__,
            "cuda_version": torch.version.cuda,
        },
        "precision": args.precision,
        "amp_benchmark_bf16_vs_fp32": amp_bench,
        "args": vars(args),
        "actor_params": actor_params,
        "total_params": total_params,
        "total_env_steps": global_step,
        "total_updates": num_updates,
        "train_wall_s": round(total_wall, 2),
        "throughput_env_steps_s": round(global_step / max(total_wall, 1e-6), 1),
        "peak_vram_mib": round(float(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)), 2),
        "exported_npz_bytes": export_npz.stat().st_size,
        "best_eval": best_eval,
        "history": history,
    }
    (out_dir / "train_summary_v6.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[v6 DONE] steps={global_step:,} wall={total_wall:.1f}s "
        f"throughput={summary['throughput_env_steps_s']:,.0f} step/s "
        f"vram={summary['peak_vram_mib']:.1f}MiB npz={summary['exported_npz_bytes']}B best={best_eval}",
        flush=True,
    )


if __name__ == "__main__":
    main()
