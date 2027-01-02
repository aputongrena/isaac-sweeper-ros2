"""v4 GPU 并行 PPO 动态避障训练脚本（在 lab5090 RTX 5090 GPU 1 上运行）。

关键工程特性：
1. 标准 PPO（正交初始化 Actor-Critic + tanh 挤压高斯动作含 Jacobian log_prob 修正 +
   GAE-λ + 截断代理目标 + 超时值自举 bootstrap + 学习率线性衰减）；
2. 纯 PyTorch CUDA 向量化 rollout（默认 B=1024, T=32, 6–8M env-steps）；
3. 严控产物路径：大体积 `.pt` 训练检查点与日志仅写到 `--out-dir`（`/data/lrq/isaac_sweeper_rl/`），
   同时导出 `< 500 KB` 的轻量化纯 NumPy `.npz` 推理权重；
4. 周期性在固定种子的留出随机化验证集上评估真实无碰撞成功率，自动保存最佳权重。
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
import torch.nn.functional as F

SRC_DIR = pathlib.Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from rl_ppo_env import GPUDynamicAvoidEnv  # noqa: E402
from rl_ppo_policy import ACTION_DIM, MAX_WEIGHTS_BYTES, OBS_DIM  # noqa: E402


def _ortho_init(layer: nn.Linear, gain: float = math.sqrt(2.0)) -> nn.Linear:
    nn.init.orthogonal_(layer.weight, gain=gain)
    nn.init.constant_(layer.bias, 0.0)
    return layer


class ActorCriticMLP(nn.Module):
    """轻量 Tanh Actor（64->128->128->2，约 25K 参数 / ~100 KB）与 Critic。"""

    def __init__(self, obs_dim: int = OBS_DIM, act_dim: int = ACTION_DIM, hidden: int = 128) -> None:
        super().__init__()
        self.actor_l0 = _ortho_init(nn.Linear(obs_dim, hidden))
        self.actor_l1 = _ortho_init(nn.Linear(hidden, hidden))
        self.actor_l2 = _ortho_init(nn.Linear(hidden, act_dim), gain=0.05)
        self.log_std = nn.Parameter(torch.full((act_dim,), -0.45))

        self.critic = nn.Sequential(
            _ortho_init(nn.Linear(obs_dim, 256)),
            nn.Tanh(),
            _ortho_init(nn.Linear(256, 256)),
            nn.Tanh(),
            _ortho_init(nn.Linear(256, 1), gain=1.0),
        )

    def actor_mean(self, obs: torch.Tensor) -> torch.Tensor:
        h0 = torch.tanh(self.actor_l0(obs))
        h1 = torch.tanh(self.actor_l1(h0))
        return self.actor_l2(h1)

    def get_value(self, obs: torch.Tensor) -> torch.Tensor:
        return self.critic(obs).squeeze(-1)

    def get_action_and_value(
        self,
        obs: torch.Tensor,
        action: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """在 pre-tanh 空间采样高斯动作，返回 (raw_action, log_prob, entropy, value)。"""
        mean = self.actor_mean(obs)
        std = torch.exp(torch.clamp(self.log_std, -2.5, 0.6))
        dist = torch.distributions.Normal(mean, std)
        if action is None:
            action = dist.sample()
        # 严格对齐 tanh 动作挤压分布的对数概率雅可比修正项
        log_prob = dist.log_prob(action).sum(dim=-1)
        log_det = (2.0 * (math.log(2.0) - action - F.softplus(-2.0 * action))).sum(dim=-1)
        log_prob = log_prob - log_det
        entropy = dist.entropy().sum(dim=-1)
        value = self.get_value(obs)
        return action, log_prob, entropy, value


def export_actor_to_npz(model: ActorCriticMLP, out_path: pathlib.Path, meta: dict[str, Any]) -> int:
    """仅导出轻量化 Actor 权重到纯 NumPy `.npz` 并强制校验 < 500 KB。"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "w0": model.actor_l0.weight.detach().cpu().numpy().astype(np.float32),
        "b0": model.actor_l0.bias.detach().cpu().numpy().astype(np.float32),
        "w1": model.actor_l1.weight.detach().cpu().numpy().astype(np.float32),
        "b1": model.actor_l1.bias.detach().cpu().numpy().astype(np.float32),
        "w2": model.actor_l2.weight.detach().cpu().numpy().astype(np.float32),
        "b2": model.actor_l2.bias.detach().cpu().numpy().astype(np.float32),
        "obs_dim": np.asarray(OBS_DIM, dtype=np.int32),
        "act_dim": np.asarray(ACTION_DIM, dtype=np.int32),
        "meta_json": np.asarray(json.dumps(meta, ensure_ascii=False)),
    }
    np.savez_compressed(out_path, **payload)
    size_bytes = out_path.stat().st_size
    if size_bytes >= MAX_WEIGHTS_BYTES:
        raise RuntimeError(f"导出权重超出 <500 KB 红线：{size_bytes} bytes ({out_path})")
    return size_bytes


@torch.no_grad()
def evaluate_policy(
    model: ActorCriticMLP,
    eval_env: GPUDynamicAvoidEnv,
    max_eval_steps: int = 240,
) -> dict[str, float]:
    """在固定种子留出随机场景集上执行一次完整确定性回合评估。"""
    model.eval()
    eval_env.reset_envs(torch.arange(eval_env.num_envs, device=eval_env.device))
    active = torch.ones(eval_env.num_envs, device=eval_env.device, dtype=torch.bool)
    safe_cnt = 0
    coll_cnt = 0
    to_cnt = 0
    ret_sum = 0.0
    len_sum = 0.0
    clr_sum = 0.0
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
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="v4 GPU 并行 PPO 动态避障训练")
    parser.add_argument("--num-envs", type=int, default=1024)
    parser.add_argument("--rollout-steps", type=int, default=32)
    parser.add_argument("--total-steps", type=int, default=8_000_000)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--lr", type=float, default=4e-4)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--clip-coef", type=float, default=0.20)
    parser.add_argument("--ent-coef", type=float, default=0.004)
    parser.add_argument("--vf-coef", type=float, default=0.50)
    parser.add_argument("--max-grad-norm", type=float, default=0.50)
    parser.add_argument("--update-epochs", type=int, default=4)
    parser.add_argument("--minibatch-size", type=int, default=4096)
    parser.add_argument("--max-ep-steps", type=int, default=240)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval-envs", type=int, default=256)
    parser.add_argument("--eval-every", type=int, default=15)
    parser.add_argument("--pool-refresh-every", type=int, default=10)
    parser.add_argument("--out-dir", default="/data/lrq/isaac_sweeper_rl")
    parser.add_argument("--export-npz", default="/data/lrq/isaac_sweeper_rl/rl_ppo_weights_v4.npz")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("训练脚本要求 CUDA GPU（请设置 CUDA_VISIBLE_DEVICES=1）")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda:0")
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    export_npz = pathlib.Path(args.export_npz)

    print(
        f"[init] device={torch.cuda.get_device_name(0)} envs={args.num_envs} "
        f"rollout={args.rollout_steps} total_steps={args.total_steps:,} hidden={args.hidden}",
        flush=True,
    )

    env = GPUDynamicAvoidEnv(
        num_envs=args.num_envs,
        device="cuda:0",
        max_steps=args.max_ep_steps,
        seed=args.seed,
        eval_mode=False,
        obs_noise=True,
    )
    eval_env = GPUDynamicAvoidEnv(
        num_envs=args.eval_envs,
        device="cuda:0",
        max_steps=args.max_ep_steps,
        seed=args.seed + 9999,
        eval_mode=True,
        obs_noise=False,
    )

    model = ActorCriticMLP(obs_dim=OBS_DIM, act_dim=ACTION_DIM, hidden=args.hidden).to(device)
    actor_params = sum(
        p.numel()
        for name, p in model.named_parameters()
        if name.startswith("actor_")
    )
    total_params = sum(p.numel() for p in model.parameters())
    print(f"[model] actor_params={actor_params:,} total_params={total_params:,}", flush=True)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, eps=1e-5)

    b = args.num_envs
    t_n = args.rollout_steps
    batch_size = b * t_n
    num_updates = max(1, args.total_steps // batch_size)

    obs_buf = torch.zeros((t_n, b, OBS_DIM), device=device, dtype=torch.float32)
    act_buf = torch.zeros((t_n, b, ACTION_DIM), device=device, dtype=torch.float32)
    logp_buf = torch.zeros((t_n, b), device=device, dtype=torch.float32)
    rew_buf = torch.zeros((t_n, b), device=device, dtype=torch.float32)
    term_buf = torch.zeros((t_n, b), device=device, dtype=torch.float32)
    trunc_buf = torch.zeros((t_n, b), device=device, dtype=torch.float32)
    val_buf = torch.zeros((t_n, b), device=device, dtype=torch.float32)

    torch.cuda.reset_peak_memory_stats(device)
    next_obs = env.get_observations()
    global_step = 0
    best_score = -1e9
    best_eval: dict[str, Any] = {}
    history: list[dict[str, Any]] = []
    t_start = time.perf_counter()

    # 滑动窗口记录训练完成回合指标
    win_done = 0
    win_safe = 0
    win_coll = 0
    win_to = 0
    win_ret = 0.0
    win_len = 0.0
    win_clr = 0.0

    for update in range(1, num_updates + 1):
        # 线性衰减学习率与熵系数
        frac = 1.0 - (update - 1) / float(num_updates)
        optimizer.param_groups[0]["lr"] = args.lr * max(0.08, frac)
        cur_ent_coef = args.ent_coef * max(0.15, frac)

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

        # GAE-λ 优势估计（超时 truncation 自举 bootstrap，不把超时误当作真实死亡）
        with torch.no_grad():
            next_val = model.get_value(next_obs)
            advantages = torch.zeros_like(rew_buf)
            last_gae = torch.zeros(b, device=device, dtype=torch.float32)
            for step in reversed(range(t_n)):
                if step == t_n - 1:
                    next_values = next_val
                else:
                    next_values = val_buf[step + 1]
                non_terminal = 1.0 - term_buf[step]
                not_done = 1.0 - torch.clamp(term_buf[step] + trunc_buf[step], 0.0, 1.0)
                delta = rew_buf[step] + args.gamma * next_values * non_terminal - val_buf[step]
                last_gae = delta + args.gamma * args.gae_lambda * not_done * last_gae
                advantages[step] = last_gae
            returns = advantages + val_buf

        b_obs = obs_buf.reshape(batch_size, OBS_DIM)
        b_act = act_buf.reshape(batch_size, ACTION_DIM)
        b_logp = logp_buf.reshape(batch_size)
        b_adv = advantages.reshape(batch_size)
        b_ret = returns.reshape(batch_size)
        b_val = val_buf.reshape(batch_size)

        pg_losses: list[float] = []
        vf_losses: list[float] = []
        ent_vals: list[float] = []
        kl_vals: list[float] = []
        inds = torch.arange(batch_size, device=device)

        for _ in range(args.update_epochs):
            perm = inds[torch.randperm(batch_size, device=device)]
            for start in range(0, batch_size, args.minibatch_size):
                mb = perm[start : start + args.minibatch_size]
                _, new_logp, ent, new_val = model.get_action_and_value(b_obs[mb], b_act[mb])
                log_ratio = torch.clamp(new_logp - b_logp[mb], -15.0, 15.0)
                ratio = torch.exp(log_ratio)
                with torch.no_grad():
                    approx_kl = ((ratio - 1.0) - log_ratio).mean().item()
                    kl_vals.append(approx_kl)

                mb_adv = b_adv[mb]
                mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)

                pg1 = -mb_adv * ratio
                pg2 = -mb_adv * torch.clamp(ratio, 1.0 - args.clip_coef, 1.0 + args.clip_coef)
                pg_loss = torch.max(pg1, pg2).mean()

                v_clipped = b_val[mb] + torch.clamp(new_val - b_val[mb], -args.clip_coef, args.clip_coef)
                v_loss_unclipped = (new_val - b_ret[mb]) ** 2
                v_loss_clipped = (v_clipped - b_ret[mb]) ** 2
                vf_loss = 0.5 * torch.max(v_loss_unclipped, v_loss_clipped).mean()

                ent_loss = ent.mean()
                loss = pg_loss - cur_ent_coef * ent_loss + args.vf_coef * vf_loss

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                optimizer.step()

                pg_losses.append(float(pg_loss.item()))
                vf_losses.append(float(vf_loss.item()))
                ent_vals.append(float(ent_loss.item()))

        torch.cuda.synchronize(device)
        elapsed_up = time.perf_counter() - t_up0
        fps_up = batch_size / max(elapsed_up, 1e-6)
        elapsed_tot = time.perf_counter() - t_start
        fps_tot = global_step / max(elapsed_tot, 1e-6)
        peak_vram_mib = float(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0))

        need_eval = (update == 1) or (update % args.eval_every == 0) or (update == num_updates)
        if need_eval:
            ev = evaluate_policy(model, eval_env, max_eval_steps=args.max_ep_steps)
            train_sr = round(100.0 * win_safe / max(1, win_done), 2) if win_done else 0.0
            train_cr = round(100.0 * win_coll / max(1, win_done), 2) if win_done else 0.0
            train_ret = round(win_ret / max(1, win_done), 3) if win_done else 0.0
            train_len = round(win_len / max(1, win_done), 2) if win_done else 0.0
            train_clr = round(win_clr / max(1, win_done), 4) if win_done else 0.0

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
                "pg_loss": round(float(np.mean(pg_losses)), 5),
                "vf_loss": round(float(np.mean(vf_losses)), 5),
                "entropy": round(float(np.mean(ent_vals)), 4),
                "approx_kl": round(float(np.mean(kl_vals)), 5),
                "eval": ev,
            }
            history.append(rec)
            win_done = win_safe = win_coll = win_to = 0
            win_ret = win_len = win_clr = 0.0

            # 选择综合最优：优先无碰成功率，其次安全净距与平均回报
            score = ev["success_rate_pct"] - 0.35 * ev["collision_rate_pct"] + 0.05 * ev["mean_return"]
            marker = ""
            if score >= best_score:
                best_score = score
                best_eval = dict(ev, update=update, env_steps=global_step)
                torch.save(
                    {
                        "model_state_dict": model.state_dict(),
                        "args": vars(args),
                        "obs_dim": OBS_DIM,
                        "act_dim": ACTION_DIM,
                        "best_eval": best_eval,
                    },
                    out_dir / "ppo_v4_best.pt",
                )
                export_actor_to_npz(
                    model,
                    export_npz,
                    {
                        "version": "v4",
                        "env_steps": global_step,
                        "update": update,
                        "eval": ev,
                        "hidden": args.hidden,
                        "actor_params": actor_params,
                    },
                )
                marker = " *BEST*"

            print(
                f"[u {update:3d}/{num_updates}] steps={global_step:9,d} | {fps_tot:9,.0f} step/s "
                f"| tr_sr={train_sr:5.1f}% tr_ret={train_ret:6.2f} "
                f"| ev_sr={ev['success_rate_pct']:5.1f}% ev_col={ev['collision_rate_pct']:4.1f}% "
                f"ev_ret={ev['mean_return']:6.2f} ev_clr={ev['mean_min_clr_m']:+.3f}m "
                f"| vram={peak_vram_mib:6.1f}MiB | {elapsed_tot:5.1f}s{marker}",
                flush=True,
            )

    # 保存最终训练检查点与完整训练曲线 JSON
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "args": vars(args),
            "obs_dim": OBS_DIM,
            "act_dim": ACTION_DIM,
        },
        out_dir / "ppo_v4_last.pt",
    )
    total_elapsed = time.perf_counter() - t_start
    peak_vram_final = float(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0))
    npz_bytes = export_npz.stat().st_size
    summary = {
        "hardware": {
            "gpu_name": torch.cuda.get_device_name(0),
            "gpu_capability": f"{torch.cuda.get_device_capability(0)[0]}.{torch.cuda.get_device_capability(0)[1]}",
            "torch": torch.__version__,
            "cuda_version": torch.version.cuda,
        },
        "args": vars(args),
        "actor_params": actor_params,
        "total_params": total_params,
        "total_env_steps": global_step,
        "total_updates": num_updates,
        "train_wall_s": round(total_elapsed, 2),
        "throughput_env_steps_s": round(global_step / max(total_elapsed, 1e-6), 1),
        "peak_vram_mib": round(peak_vram_final, 2),
        "exported_npz_bytes": npz_bytes,
        "best_eval": best_eval,
        "history": history,
    }
    log_json = out_dir / "train_summary_v4.json"
    log_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[done] total_steps={global_step:,} wall={total_elapsed:.1f}s "
        f"throughput={summary['throughput_env_steps_s']:,.0f} env-steps/s "
        f"peak_vram={peak_vram_final:.1f} MiB npz={npz_bytes} bytes best_eval={best_eval}",
        flush=True,
    )


if __name__ == "__main__":
    main()
