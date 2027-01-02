"""零外部依赖、中英双语离线交互回放器生成器（支持 v3 动态行人 + GPU-MPPI + v5/v6 PPO+Shield）。

功能特性：
- 零外部 CDN / 零网络请求（HTML 中不出现任何 `http://` 或 `https://` 外链）；
- 完整中英双语切换（btn-lang + localStorage 持久化），键集合 100% 对称；
- 双场景套组切换：
  1) 经典 6 场景对照（Pure Pursuit / 原始 DWA / 膨胀层平滑路径 + DWA）；
  2) 动态行人 8 场景五方同台对照（DWA / Smoothed + DWA / GPU-MPPI / PPO-v5 + Shield / PPO-v6 (CNN+LiDAR) + Shield）；
- 安全护盾介入高亮：当 `shield_intervened=true` 时，在轨迹与车体周围渲染动态脉冲环、标称→安全指令与精确介入率统计；
- v6 多模态局部感知演示：内嵌纯 NumPy 实测导出的 `32×32` 双通道旋转占据栅格与 36 线极坐标激光（支持前方 60° 盲区遮挡演示开关）；
- 内嵌 RTX 5090 实测数据看板：
  - v3 MPPI 并行采样规模缩放与批量多环境吞吐；
  - v5/v6 Sim-to-Real 1,000 局压测与 300 局 90° 盲区抗遮挡消融（严格读取 JSON 报告，零编造）；
- 体积受控（通过去重共享障碍序列、MPPI 采样束抽样与稀疏 uint16 base64 栅格保持 `< 3.5 MB`）；
- 响应式（360px 窄屏可用）、深浅色主题、完整键盘快捷键与无障碍语义。
"""

from __future__ import annotations

import argparse
import base64
import json
import math
import pathlib
import sys
import time
from typing import Any

import numpy as np

SRC_DIR = pathlib.Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

_HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Isaac Sweeper v6 · DWA / GPU-MPPI / PPO-v5 / PPO-v6 + Shield 离线交互回放器</title>
<style>
  :root {
    --bg: #0b1120;
    --surface: #111a2e;
    --surface-2: #17233b;
    --border: #263554;
    --text: #eef2ff;
    --text-muted: #9fb0d0;
    --pp: #f59e0b;
    --dwa: #38bdf8;
    --smdwa: #10b981;
    --mppi: #a78bfa;
    --ppov5: #fb923c;
    --ppov6: #facc15;
    --shield: #ff4d6d;
    --ok: #34d399;
    --danger: #fb7185;
    --wall: #334155;
    --obs: #64748b;
    --grid: rgba(148, 163, 184, 0.14);
    --focus: #7dd3fc;
    --shadow: 0 12px 30px rgba(2, 6, 23, 0.45);
    --radius: 14px;
    --canvas-bg: #070d1a;
  }
  [data-theme="light"] {
    --bg: #f4f6fb;
    --surface: #ffffff;
    --surface-2: #eef2f9;
    --border: #cbd5e1;
    --text: #0f172a;
    --text-muted: #475569;
    --pp: #b45309;
    --dwa: #0369a1;
    --smdwa: #047857;
    --mppi: #6d28d9;
    --ppov5: #c2410c;
    --ppov6: #a16207;
    --shield: #e11d48;
    --ok: #047857;
    --danger: #be123c;
    --wall: #475569;
    --obs: #64748b;
    --grid: rgba(71, 85, 105, 0.16);
    --focus: #0284c7;
    --shadow: 0 8px 24px rgba(15, 23, 42, 0.08);
    --canvas-bg: #f8fafc;
  }
  * { box-sizing: border-box; }
  html, body {
    margin: 0;
    padding: 0;
    background: var(--bg);
    color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif;
    line-height: 1.5;
    overflow-x: hidden;
  }
  .skip-link {
    position: absolute;
    left: -9999px;
    top: 8px;
    background: var(--dwa);
    color: #06121f;
    padding: 10px 14px;
    border-radius: 8px;
    font-weight: 700;
    z-index: 200;
    text-decoration: none;
  }
  .skip-link:focus { left: 12px; outline: 3px solid var(--focus); }
  :focus-visible { outline: 3px solid var(--focus); outline-offset: 2px; }
  .wrap { max-width: 1360px; margin: 0 auto; padding: 16px; }
  header.topbar {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    margin-bottom: 12px;
  }
  .brand h1 { margin: 0; font-size: clamp(1.08rem, 2.2vw, 1.52rem); letter-spacing: -0.01em; }
  .brand p { margin: 2px 0 0; color: var(--text-muted); font-size: 0.87rem; }
  .top-actions { display: flex; flex-wrap: wrap; gap: 8px; }
  .btn, .chip, select {
    appearance: none;
    border: 1px solid var(--border);
    background: var(--surface);
    color: var(--text);
    border-radius: 10px;
    min-height: 44px;
    padding: 8px 12px;
    font: inherit;
    font-size: 0.84rem;
    font-weight: 600;
    cursor: pointer;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    gap: 6px;
    text-decoration: none;
    transition: border-color 0.15s ease, background 0.15s ease;
  }
  .chip-sm { min-height: 36px; padding: 5px 10px; font-size: 0.79rem; border-radius: 999px; }
  .btn:hover, .chip:hover, select:hover { border-color: var(--focus); background: var(--surface-2); }
  .btn[aria-pressed="true"], .chip[aria-pressed="true"] {
    background: var(--dwa);
    color: #06121f;
    border-color: var(--dwa);
  }
  [data-theme="light"] .btn[aria-pressed="true"],
  [data-theme="light"] .chip[aria-pressed="true"] { color: #ffffff; }
  #tgl-mppi-fan[aria-pressed="true"] { background: var(--mppi); border-color: var(--mppi); color: #ffffff; }
  #tgl-dynamic-mode[aria-pressed="true"] { background: var(--danger); border-color: var(--danger); color: #ffffff; }
  #tgl-v6-ego[aria-pressed="true"] { background: var(--ppov6); border-color: var(--ppov6); color: #111827; }
  #tgl-occ60[aria-pressed="true"] { background: var(--shield); border-color: var(--shield); color: #ffffff; }
  .planner-pill[aria-pressed="false"] { opacity: 0.45; background: var(--surface); color: var(--text-muted); border-color: var(--border); }
  .planner-pill[aria-pressed="true"] { background: var(--surface-2); color: var(--text); border-width: 2px; }
  .planner-pill[data-planner="DWA"][aria-pressed="true"] { border-color: var(--dwa); }
  .planner-pill[data-planner="Smoothed + DWA"][aria-pressed="true"] { border-color: var(--smdwa); }
  .planner-pill[data-planner="GPU-MPPI"][aria-pressed="true"] { border-color: var(--mppi); }
  .planner-pill[data-planner="PPO-v5 + Shield"][aria-pressed="true"] { border-color: var(--ppov5); }
  .planner-pill[data-planner="PPO-v6 (CNN+LiDAR) + Shield"][aria-pressed="true"] { border-color: var(--ppov6); }
  .btn-primary { background: var(--dwa); color: #06121f; border-color: var(--dwa); }
  [data-theme="light"] .btn-primary { color: #ffffff; }
  .btn-shield { border-color: var(--shield); color: var(--shield); }
  .btn-shield:hover { background: rgba(255, 77, 109, 0.14); border-color: var(--shield); }
  .kbd {
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    font-size: 0.72rem;
    padding: 1px 5px;
    border-radius: 5px;
    border: 1px solid var(--border);
    background: var(--surface-2);
    color: var(--text-muted);
  }
  nav.scenario-nav { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 12px; }
  .suite-bar { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; margin-bottom: 10px; }
  .planner-bar { display: flex; flex-wrap: wrap; align-items: center; gap: 6px; margin-top: 10px; }
  .card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    box-shadow: var(--shadow);
    padding: 14px;
    margin-bottom: 14px;
  }
  .canvas-grid { display: grid; grid-template-columns: 1fr; gap: 12px; }
  .canvas-grid.split { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .stage-box {
    background: var(--canvas-bg);
    border: 1px solid var(--border);
    border-radius: 12px;
    overflow: hidden;
    position: relative;
  }
  .stage-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 8px 12px;
    border-bottom: 1px solid var(--border);
    background: var(--surface-2);
    font-size: 0.83rem;
    font-weight: 600;
    gap: 8px;
    flex-wrap: wrap;
  }
  .legend { display: inline-flex; flex-wrap: wrap; gap: 9px; font-size: 0.78rem; color: var(--text-muted); }
  .dot { display: inline-block; width: 10px; height: 10px; border-radius: 50%; vertical-align: middle; margin-right: 4px; }
  .dot-pp { background: var(--pp); }
  .dot-dwa { background: var(--dwa); }
  .dot-smdwa { background: var(--smdwa); }
  .dot-mppi { background: var(--mppi); }
  .dot-ppov5 { background: var(--ppov5); }
  .dot-ppov6 { background: var(--ppov6); }
  .dot-shield { background: var(--shield); box-shadow: 0 0 0 2px rgba(255, 77, 109, 0.35); }
  .dot-col { background: var(--danger); }
  canvas.stage-canvas { display: block; width: 100%; height: 420px; touch-action: manipulation; }

  .ego-panel {
    margin-top: 12px;
    padding: 12px;
    background: var(--surface-2);
    border: 1px solid var(--border);
    border-radius: 12px;
  }
  .ego-head {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    margin-bottom: 10px;
    font-size: 0.85rem;
    font-weight: 700;
  }
  .ego-grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 12px; align-items: start; }
  .ego-card {
    background: var(--canvas-bg);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 10px;
    display: flex;
    flex-direction: column;
    align-items: center;
    gap: 6px;
  }
  .ego-card-title { font-size: 0.8rem; font-weight: 700; text-align: center; }
  .ego-canvas { width: 224px; height: 224px; max-width: 100%; image-rendering: pixelated; border-radius: 6px; border: 1px solid var(--border); }
  .ego-polar { width: 224px; height: 224px; max-width: 100%; border-radius: 6px; border: 1px solid var(--border); }
  .ego-caption { font-size: 0.76rem; color: var(--text-muted); text-align: center; }

  .controls { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; margin-top: 12px; }
  .timeline-wrap { flex: 1 1 220px; display: flex; flex-direction: column; gap: 4px; min-width: 180px; }
  .timeline-meta { display: flex; justify-content: space-between; font-size: 0.8rem; color: var(--text-muted); font-variant-numeric: tabular-nums; }
  .scrubber-box { position: relative; display: flex; align-items: center; min-height: 32px; }
  input[type="range"] { width: 100%; min-height: 32px; accent-color: var(--dwa); cursor: pointer; margin: 0; }
  .tick-marks { position: absolute; left: 6px; right: 6px; bottom: 0; height: 7px; pointer-events: none; }
  .tick-dot { position: absolute; bottom: 0; width: 3px; height: 5px; border-radius: 2px; background: var(--danger); transform: translateX(-50%); }
  .tick-shield { position: absolute; bottom: 0; width: 4px; height: 7px; border-radius: 2px; background: var(--ppov6); transform: translateX(-50%); }
  .telemetry { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 10px; margin-top: 12px; }
  .telemetry.five { grid-template-columns: repeat(5, minmax(0, 1fr)); }
  .tel-card { background: var(--surface-2); border: 1px solid var(--border); border-radius: 10px; padding: 10px 11px; transition: border-color 0.15s ease, box-shadow 0.15s ease; }
  .tel-card.shield-active { border-color: var(--shield); box-shadow: 0 0 0 2px rgba(255, 77, 109, 0.35); }
  .tel-title { display: flex; align-items: center; justify-content: space-between; font-weight: 700; font-size: 0.83rem; margin-bottom: 6px; gap: 4px; flex-wrap: wrap; }
  .tel-title-name { display: inline-flex; align-items: center; gap: 5px; }
  .badge { font-size: 0.7rem; font-weight: 700; padding: 2px 7px; border-radius: 999px; border: 1px solid currentColor; white-space: nowrap; }
  .badge-ok { color: var(--ok); }
  .badge-danger { color: var(--danger); }
  .badge-warn { color: var(--pp); }
  .badge-shield { color: #ffffff; background: var(--shield); border-color: var(--shield); animation: shieldPulse 0.9s infinite alternate; }
  @keyframes shieldPulse { from { opacity: 0.78; } to { opacity: 1.0; } }
  .kv { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 6px; font-size: 0.79rem; font-variant-numeric: tabular-nums; }
  .kv span { display: block; color: var(--text-muted); font-size: 0.7rem; }
  .gpu-banner {
    display: flex; flex-wrap: wrap; gap: 8px 10px; align-items: center;
    padding: 10px 12px; border-radius: 10px; background: var(--surface-2);
    border: 1px solid var(--border); font-size: 0.82rem; margin-bottom: 12px;
  }
  .gpu-pill {
    padding: 3px 9px; border-radius: 999px; font-weight: 700; font-size: 0.75rem;
    background: rgba(167, 139, 250, 0.16); color: var(--mppi); border: 1px solid rgba(167, 139, 250, 0.45);
  }
  .gpu-pill.amber { background: rgba(251, 146, 60, 0.16); color: var(--ppov5); border-color: rgba(251, 146, 60, 0.45); }
  .gpu-pill.gold { background: rgba(250, 204, 21, 0.15); color: var(--ppov6); border-color: rgba(250, 204, 21, 0.45); }
  .gpu-pill.shield { background: rgba(255, 77, 109, 0.16); color: var(--shield); border-color: rgba(255, 77, 109, 0.45); }
  .kpi-grid { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 10px; margin-bottom: 12px; }
  .kpi-box { background: var(--surface-2); border: 1px solid var(--border); border-radius: 10px; padding: 10px 12px; }
  .kpi-label { font-size: 0.74rem; color: var(--text-muted); }
  .kpi-val { font-size: 1.25rem; font-weight: 800; font-variant-numeric: tabular-nums; margin-top: 2px; }
  .kpi-sub { font-size: 0.73rem; color: var(--text-muted); margin-top: 2px; }
  .chart-grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 12px; margin: 10px 0 14px; }
  .chart-box { background: var(--canvas-bg); border: 1px solid var(--border); border-radius: 10px; padding: 10px 12px; }
  .chart-box h3 { margin: 0 0 8px; font-size: 0.85rem; }
  .bar-chart { display: flex; align-items: flex-end; justify-content: space-around; gap: 10px; height: 186px; padding: 24px 8px 26px; border-bottom: 1px solid var(--border); position: relative; }
  .bar-group { flex: 1 1 0; display: flex; flex-direction: column; align-items: center; justify-content: flex-end; height: 100%; position: relative; min-width: 44px; }
  .bar-pair { display: flex; align-items: flex-end; justify-content: center; gap: 4px; width: 100%; height: 100%; }
  .bar-col { display: flex; flex-direction: column; align-items: center; justify-content: flex-end; height: 100%; width: 28px; max-width: 46%; }
  .bar-val { font-size: 0.68rem; font-weight: 700; color: var(--text); margin-bottom: 2px; font-variant-numeric: tabular-nums; white-space: nowrap; }
  .bar-fill { width: 100%; border-radius: 4px 4px 0 0; min-height: 2px; }
  .bar-label { position: absolute; bottom: -22px; left: 50%; transform: translateX(-50%); font-size: 0.69rem; color: var(--text-muted); white-space: nowrap; text-align: center; }
  .bar-sub { font-size: 0.62rem; opacity: 0.85; display: block; }
  .chart-legend { display: flex; flex-wrap: wrap; gap: 10px; justify-content: center; margin-top: 28px; font-size: 0.72rem; color: var(--text-muted); }
  .chart-legend i { display: inline-block; width: 10px; height: 10px; border-radius: 2px; margin-right: 4px; vertical-align: middle; }
  .section-subhead { margin: 14px 0 6px; font-size: 0.9rem; font-weight: 700; color: var(--text); }
  .sub-note { font-size: 0.79rem; color: var(--text-muted); margin: 4px 0 8px; }
  .table-scroll { overflow-x: auto; -webkit-overflow-scrolling: touch; }
  table { width: 100%; border-collapse: collapse; min-width: 680px; font-size: 0.82rem; font-variant-numeric: tabular-nums; }
  th, td { text-align: left; padding: 7px 9px; border-bottom: 1px solid var(--border); }
  th { color: var(--text-muted); font-weight: 700; background: var(--surface-2); }
  tbody tr { cursor: pointer; }
  tbody tr:hover { background: var(--surface-2); }
  tbody tr.active-row { background: rgba(56, 189, 248, 0.14); }
  .sr-only { position: absolute; width: 1px; height: 1px; padding: 0; margin: -1px; overflow: hidden; clip: rect(0, 0, 0, 0); white-space: nowrap; border: 0; }
  .modal-backdrop { position: fixed; inset: 0; background: rgba(2, 6, 23, 0.72); display: none; align-items: center; justify-content: center; padding: 16px; z-index: 100; }
  .modal-backdrop.open { display: flex; }
  .modal { background: var(--surface); border: 1px solid var(--border); border-radius: var(--radius); max-width: 560px; width: 100%; padding: 18px; box-shadow: var(--shadow); }
  .modal h2 { margin: 0 0 10px; font-size: 1.1rem; }
  .shortcut-list { display: grid; grid-template-columns: 1fr 1fr; gap: 8px 14px; font-size: 0.84rem; margin-bottom: 14px; }
  .shortcut-list div { display: flex; align-items: center; justify-content: space-between; gap: 6px; padding: 4px 0; border-bottom: 1px dashed var(--border); }
  footer { text-align: center; color: var(--text-muted); font-size: 0.79rem; padding: 12px 0 20px; }
  @media (max-width: 1120px) {
    .telemetry.five { grid-template-columns: repeat(3, minmax(0, 1fr)); }
    .kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  }
  @media (max-width: 860px) {
    .canvas-grid.split { grid-template-columns: 1fr; }
    .telemetry, .telemetry.five { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    .chart-grid, .ego-grid { grid-template-columns: 1fr; }
    canvas.stage-canvas { height: 320px; }
  }
  @media (max-width: 540px) {
    .wrap { padding: 10px; }
    .card { padding: 10px; }
    canvas.stage-canvas { height: 260px; }
    .telemetry, .telemetry.five, .kpi-grid { grid-template-columns: 1fr; }
    .shortcut-list { grid-template-columns: 1fr; }
    .kbd { display: none; }
    .top-actions .btn { flex: 1 1 auto; }
  }
  @media (prefers-reduced-motion: reduce) {
    * { transition: none !important; animation: none !important; }
  }
</style>
</head>
<body>
<a class="skip-link" href="#main-content" id="skip-link">跳至主内容</a>
<div class="wrap">
  <header class="topbar">
    <div class="brand">
      <h1 id="page-title">Isaac Sweeper v6 · DWA / GPU-MPPI / PPO-v5 / PPO-v6 + Shield 回放器</h1>
      <p id="scenario-desc">加载中...</p>
    </div>
    <div class="top-actions">
      <button type="button" class="btn" id="btn-lang" aria-label="Switch language">EN</button>
      <button type="button" class="btn" id="btn-mode" aria-pressed="false" aria-label="切换叠加或并排对比视图"><span id="lbl-mode">并排视图</span> <span class="kbd">M</span></button>
      <button type="button" class="btn" id="btn-theme" aria-pressed="false" aria-label="切换深浅色主题"><span id="lbl-theme">浅色主题</span> <span class="kbd">D</span></button>
      <button type="button" class="btn" id="btn-help" aria-haspopup="dialog" aria-label="打开快捷键说明"><span id="lbl-help">快捷键</span> <span class="kbd">?</span></button>
    </div>
  </header>

  <div class="suite-bar" role="group" aria-label="基准套组与动态模式">
    <button type="button" class="chip" id="tgl-dynamic-mode" aria-pressed="false"><span id="lbl-dyn-mode">动态行人模式（v3–v6 五方对照）</span> <span class="kbd">G</span></button>
    <span id="suite-hint" style="font-size:0.82rem;color:var(--text-muted);">当前：经典 6 场景对照</span>
  </div>

  <nav class="scenario-nav" id="scenario-nav" aria-label="测试场景切换"></nav>

  <main id="main-content">
    <section class="card" aria-label="轨迹可视化回放区">
      <div id="canvas-grid" class="canvas-grid">
        <div class="stage-box" id="box-primary">
          <div class="stage-head">
            <span id="stage-label-primary">叠加对比视图</span>
            <span class="legend" id="legend-primary"></span>
          </div>
          <canvas class="stage-canvas" id="canvas-primary" role="img" aria-label="轨迹回放画布"></canvas>
        </div>
        <div class="stage-box" id="box-secondary" hidden>
          <div class="stage-head">
            <span id="stage-label-secondary">PPO-v5 / PPO-v6 + Shield</span>
            <span class="legend" id="legend-secondary"></span>
          </div>
          <canvas class="stage-canvas" id="canvas-secondary" role="img" aria-label="对照方案独立轨迹回放画布"></canvas>
        </div>
      </div>

      <div class="planner-bar" id="planner-bar" role="group" aria-label="同屏策略图层显隐开关" hidden></div>

      <div class="controls" role="group" aria-label="回放控制">
        <button type="button" class="btn btn-primary" id="btn-play" aria-pressed="false"><span id="lbl-play">播放</span> <span class="kbd">Space</span></button>
        <button type="button" class="btn" id="btn-prev"><span id="lbl-prev">上一帧</span> <span class="kbd">←</span></button>
        <button type="button" class="btn" id="btn-next"><span id="lbl-next">下一帧</span> <span class="kbd">→</span></button>
        <button type="button" class="btn btn-shield" id="btn-next-shield" hidden><span id="lbl-next-shield">跳至护盾介入</span> <span class="kbd">N</span></button>
        <button type="button" class="btn" id="btn-reset"><span id="lbl-reset">重置</span> <span class="kbd">R</span></button>
        <select id="sel-speed" aria-label="回放倍速">
          <option value="0.5">0.5×</option>
          <option value="1" selected>1×</option>
          <option value="2">2×</option>
          <option value="4">4×</option>
        </select>
        <div class="timeline-wrap">
          <div class="timeline-meta">
            <span id="time-readout">t = 0.0 s / 0.0 s</span>
            <span id="frame-readout">0 / 0</span>
          </div>
          <div class="scrubber-box">
            <input type="range" id="scrubber" min="0" max="0" step="1" value="0" aria-label="拖动回放时间轴">
            <div class="tick-marks" id="tick-marks" aria-hidden="true"></div>
          </div>
        </div>
      </div>

      <div class="controls" role="group" aria-label="图层显示开关">
        <button type="button" class="chip" id="tgl-trails" aria-pressed="true"><span id="lbl-trails">历史轨迹</span> <span class="kbd">T</span></button>
        <button type="button" class="chip" id="tgl-margin" aria-pressed="true"><span id="lbl-margin">安全裕度圈</span> <span class="kbd">A</span></button>
        <button type="button" class="chip" id="tgl-arc" aria-pressed="true"><span id="lbl-arc">预测弧</span> <span class="kbd">L</span></button>
        <button type="button" class="chip" id="tgl-mppi-fan" aria-pressed="true"><span id="lbl-mppi-fan">MPPI 采样束</span> <span class="kbd">F</span></button>
        <button type="button" class="chip" id="tgl-smooth-path" aria-pressed="true"><span id="lbl-smooth-path">平滑参考路径</span> <span class="kbd">S</span></button>
        <button type="button" class="chip" id="tgl-inflation" aria-pressed="true"><span id="lbl-inflation">膨胀代价热力图</span> <span class="kbd">I</span></button>
        <button type="button" class="chip" id="tgl-v6-ego" aria-pressed="true"><span id="lbl-v6-ego">v6 局部栅格 HUD</span> <span class="kbd">V</span></button>
        <button type="button" class="chip" id="tgl-occ60" aria-pressed="false"><span id="lbl-occ60">60° 盲区演示</span> <span class="kbd">O</span></button>
      </div>

      <div class="ego-panel" id="ego-panel" hidden>
        <div class="ego-head">
          <span id="ego-title">v6 局部感知视图（纯 NumPy 实测帧导出）</span>
          <span id="ego-status" style="font-size:0.78rem;color:var(--text-muted);font-weight:500;">—</span>
        </div>
        <div class="ego-grid">
          <div class="ego-card">
            <div class="ego-card-title" id="ego-grid-title">32×32 双通道旋转占据栅格（CNN 分支）</div>
            <canvas class="ego-canvas" id="canvas-ego-grid" width="224" height="224" role="img" aria-label="v6 局部 32x32 双通道占据栅格"></canvas>
            <div class="ego-caption" id="ego-grid-cap">前向 [-1.2, +3.6] m · 横向 ±2.4 m · 青蓝=静态障碍 · 洋红=行人外推热力</div>
          </div>
          <div class="ego-card">
            <div class="ego-card-title" id="ego-lidar-title">36 线激光极坐标扫描 + 60° 盲区对照</div>
            <canvas class="ego-polar" id="canvas-ego-lidar" width="224" height="224" role="img" aria-label="v6 36 线激光极坐标扫描"></canvas>
            <div class="ego-caption" id="ego-lidar-cap">量程 3.5 m · 开启「60° 盲区演示」后前方 6 条射线丢失，但 CNN 栅格仍可见障碍</div>
          </div>
        </div>
      </div>

      <div class="telemetry" id="telemetry-grid"></div>
    </section>

    <section class="card" aria-label="基准汇总与分场景对比表">
      <div class="stage-head" style="border-radius:10px 10px 0 0;margin:-14px -14px 12px;">
        <span id="tbl-card-title">汇总与分场景指标对比（点击行可切换场景）</span>
      </div>
      <div class="table-scroll">
        <table>
          <thead id="summary-head"></thead>
          <tbody id="summary-body"></tbody>
        </table>
      </div>
      <div class="table-scroll" style="margin-top:12px;">
        <table>
          <thead id="detail-head"></thead>
          <tbody id="detail-body"></tbody>
        </table>
      </div>
    </section>

    <section class="card" id="v5v6-panel" hidden aria-label="v5/v6 Sim-to-Real 与 90° 盲区抗遮挡实测看板">
      <div class="stage-head" style="border-radius:10px 10px 0 0;margin:-14px -14px 12px;">
        <span id="v5v6-panel-title">v5/v6 Sim-to-Real &amp; 90° 盲区抗遮挡实测数据看板</span>
      </div>
      <div class="gpu-banner" id="v5v6-banner"></div>
      <div class="kpi-grid" id="v5v6-kpis"></div>

      <div class="chart-grid">
        <div class="chart-box">
          <h3 id="chart-s2r-title">1,000 局 Sim-to-Real 严苛压测成功率（%）</h3>
          <div id="chart-s2r-wrap"></div>
        </div>
        <div class="chart-box">
          <h3 id="chart-occ-title">300 局激光丢点 / 盲区消融：v5 纯向量 vs v6 多模态</h3>
          <div id="chart-occ-wrap"></div>
        </div>
      </div>

      <div class="section-subhead" id="v5v6-clean-sub">干净 8 动态行人基准汇总（含纯 NumPy 护盾介入率）</div>
      <div class="sub-note" id="v5v6-clean-note"></div>
      <div class="table-scroll">
        <table>
          <thead id="v5v6-clean-head"></thead>
          <tbody id="v5v6-clean-body"></tbody>
        </table>
      </div>

      <div class="section-subhead" id="v5v6-s2r-sub">v5 1,000 局 Sim-to-Real 压测（±12% 打滑 / 10% 丢点 / 0.035m 噪声 / 1 拍延迟）</div>
      <div class="sub-note" id="v5v6-s2r-note"></div>
      <div class="table-scroll">
        <table>
          <thead id="v5v6-s2r-head"></thead>
          <tbody id="v5v6-s2r-body"></tbody>
        </table>
      </div>

      <div class="section-subhead" id="v6-s2r-sub">v6 1,000 局 Sim-to-Real + 60° 扇区遮挡压测</div>
      <div class="sub-note" id="v6-s2r-note"></div>
      <div class="table-scroll">
        <table>
          <thead id="v6-s2r-head"></thead>
          <tbody id="v6-s2r-body"></tbody>
        </table>
      </div>

      <div class="section-subhead" id="v6-occ-sub">300 局抗激光丢点与连续盲区消融（0% / 15%+60° / 30%+90°）</div>
      <div class="table-scroll">
        <table>
          <thead id="v6-occ-head"></thead>
          <tbody id="v6-occ-body"></tbody>
        </table>
      </div>

      <div class="section-subhead" id="v6-lat-sub">v6 RTX 5090 FP32 vs BF16 推理吞吐与纯 NumPy 单拍耗时</div>
      <div class="sub-note" id="v6-lat-note"></div>
      <div class="table-scroll">
        <table>
          <thead id="v6-lat-head"></thead>
          <tbody id="v6-lat-body"></tbody>
        </table>
      </div>
    </section>

    <section class="card" id="gpu-panel" hidden aria-label="RTX 5090 GPU 1 实测基准">
      <div class="stage-head" style="border-radius:10px 10px 0 0;margin:-14px -14px 12px;">
        <span id="gpu-panel-title">RTX 5090 GPU 1 实测 MPPI 并行采样与吞吐基准</span>
      </div>
      <div class="gpu-banner" id="gpu-banner"></div>
      <div class="section-subhead" id="gpu-dyn-sub">动态行人 8 场景实测对比</div>
      <div class="table-scroll">
        <table>
          <thead id="gpu-dyn-head"></thead>
          <tbody id="gpu-dyn-body"></tbody>
        </table>
      </div>
      <div class="section-subhead" id="gpu-scale-sub">单环境采样规模缩放（B=1, T=20，CUDA Event 同步）</div>
      <div class="table-scroll">
        <table>
          <thead id="gpu-scale-head"></thead>
          <tbody id="gpu-scale-body"></tbody>
        </table>
      </div>
      <div class="section-subhead" id="gpu-batch-sub">批量多环境压力吞吐（B × K, T=20）</div>
      <div class="table-scroll">
        <table>
          <thead id="gpu-batch-head"></thead>
          <tbody id="gpu-batch-body"></tbody>
        </table>
      </div>
    </section>
  </main>

  <div class="sr-only" id="live-region" aria-live="polite" aria-atomic="true"></div>
  <footer id="footer-txt">离线单文件生成（零外部 CDN / 零网络请求） · 纯 NumPy 权重闭环导出 · 数据严格读取自 docs/v5_sim2real_benchmark.json 与 docs/v6_multimodal_benchmark.json</footer>
</div>

<div class="modal-backdrop" id="help-modal" role="dialog" aria-modal="true" aria-labelledby="help-title">
  <div class="modal">
    <h2 id="help-title">键盘快捷键</h2>
    <div class="shortcut-list" id="shortcut-list"></div>
    <button type="button" class="btn btn-primary" id="btn-close-help" style="width:100%;">关闭</button>
  </div>
</div>

<script id="bench-data" type="application/json">__BENCH_PAYLOAD__</script>
<script>
(() => {
  "use strict";
  const DATA = JSON.parse(document.getElementById("bench-data").textContent);
  const META = DATA.meta;
  const WALLS = DATA.walls || [];
  const COSTMAPS = DATA.costmaps || {};
  const LEGACY_SCENARIOS = DATA.scenarios || [];
  const V3 = DATA.v3 || null;
  const V5 = DATA.v5 || null;
  const V6 = DATA.v6 || null;
  const DYN_SCENARIOS = (V3 && V3.scenarios) ? V3.scenarios : [];
  const HAS_DYNAMIC = DYN_SCENARIOS.length > 0;
  const REDUCED_MOTION = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  const PPO_V5_KEY = "PPO-v5 + Shield";
  const PPO_V6_KEY = "PPO-v6 (CNN+LiDAR) + Shield";
  const ALL_DYN_ORDER = ["DWA", "Smoothed + DWA", "GPU-MPPI", PPO_V5_KEY, PPO_V6_KEY];
  const OCC_META = (V3 && V3.ego_meta) ? V3.ego_meta : {
    grid_size: 32,
    grid_res: 0.15,
    grid_x_min: -1.2,
    grid_y_min: -2.4,
    n_rays: 36,
    max_lidar_range: 3.5,
    occ_start_ray: 15,
    occ_width_rays: 6,
    occ_deg: 60,
  };

  const I18N = {
    zh: {
      pageTitle: "Isaac Sweeper v6 · DWA / GPU-MPPI / PPO-v5 / PPO-v6 + Shield 回放器",
      skip: "跳至主内容",
      splitOn: "并排视图",
      splitOff: "叠加视图",
      themeLight: "浅色主题",
      themeDark: "深色主题",
      help: "快捷键",
      close: "关闭",
      play: "播放",
      pause: "暂停",
      prev: "上一帧",
      next: "下一帧",
      nextShield: "跳至护盾介入",
      reset: "重置",
      trails: "历史轨迹",
      margin: "安全裕度圈",
      arc: "预测弧",
      mppiFan: "MPPI 采样束",
      smoothPath: "平滑参考路径",
      inflation: "膨胀代价热力图",
      v6Ego: "v6 局部栅格 HUD",
      occ60: "60° 盲区演示",
      dynMode: "动态行人模式（v3–v6 五方对照）",
      suiteLegacy: "当前：经典 6 场景对照（Pure Pursuit / DWA / Smoothed + DWA）",
      suiteDyn: "当前：动态行人 8 场景五方对照（DWA / 平滑 DWA / GPU-MPPI / PPO-v5+Shield / PPO-v6+Shield）",
      suiteDyn3: "当前：v3 动态行人 8 场景（DWA / Smoothed + DWA / GPU-MPPI）",
      overlayLegacy: "叠加对比视图（PP 虚线 / DWA 天蓝 / 平滑 DWA 青绿）",
      overlayDyn: "动态叠层视图（含护盾介入脉冲环与历史介入标点）",
      splitLeftLegacy: "原始折线 + DWA（对照）",
      splitRightLegacy: "膨胀层平滑路径 + DWA",
      splitLeftDyn: "经典 / 采样：DWA · 平滑 DWA · GPU-MPPI",
      splitRightDyn: "强化学习 + 护盾：PPO-v5 · PPO-v6 (CNN+LiDAR)",
      splitLeftDyn3: "Smoothed + DWA（静态快照对照）",
      splitRightDyn3: "GPU-MPPI（并行采样束 + 恒速外推）",
      plannerToggleLabel: "同屏图层：",
      kv: {
        v: "线速度 v",
        w: "角速度 w",
        clr: "当前净距",
        minClr: "最小净距",
        tArr: "时长 / 步数",
        ms: "平均耗时",
        st: "状态",
        shRate: "护盾介入率",
        nom: "标称→安全",
      },
      ok: "安全到达",
      col: "碰撞",
      miss: "未到达",
      shieldOn: "护盾介入中",
      shieldHitCanvas: "护盾",
      egoTitle: "v6 局部感知视图（纯 NumPy 闭环实测导出）",
      egoGridTitle: "32×32 双通道旋转占据栅格（CNN 分支）",
      egoGridCap: "前向 [-1.2, +3.6] m · 横向 ±2.4 m · 青蓝=静态障碍 · 洋红=动态行人预测热力",
      egoLidarTitle: "36 线激光极坐标扫描 + 60° 盲区演示",
      egoLidarCap: "量程 3.5 m · 开启「60° 盲区演示」隐藏前方 6 条射线，CNN 栅格仍可见障碍",
      egoLidarCapOn: "盲区演示已开启：前方 60°（6 线）激光丢失 → 左侧 CNN 栅格仍完整保留行人/墙体",
      egoFramePrefix: "帧同步",
      egoGridFallback: "最近关键帧",
      egoNoData: "当前场景未内嵌 v6 局部栅格",
      tblTitle: "汇总与分场景指标对比（点击行可切换场景）",
      v5v6Title: "v5/v6 Sim-to-Real & 90° 盲区抗遮挡实测数据看板",
      chartS2RTitle: "1,000 局 Sim-to-Real 严苛压测成功率（%）",
      chartOccTitle: "300 局抗激光丢点 / 盲区消融：v5 纯向量 vs v6 多模态",
      chartClean: "干净激光",
      chartDrop15: "15%丢+60°",
      chartDrop30: "30%丢+90°",
      v5v6CleanSub: "干净 8 动态行人基准（综合 v5 与 v6 报告）",
      v5v6S2RSub: "v5 1,000 局 Sim-to-Real 压测（±12% 打滑 / 10% 丢点 / 0.035m 噪声 / 1 拍延迟）",
      v6S2RSub: "v6 1,000 局 Sim-to-Real + 60° 扇区遮挡压测（15% 丢点 / 50% 概率 60° 盲区）",
      v6OccSub: "300 局抗激光丢点与连续盲区消融（0% / 15%+60° / 30%+90°）",
      v6LatSub: "v6 RTX 5090 FP32 vs BF16 推理吞吐与纯 NumPy 单拍延迟",
      gpuTitle: "RTX 5090 GPU 1 实测 MPPI 并行采样与吞吐基准",
      gpuDynSub: "动态行人 8 场景实测对比（DWA vs Smoothed + DWA vs GPU-MPPI）",
      gpuScaleSub: "单环境采样规模缩放（B=1, T=20，CUDA Event 同步计时）",
      gpuBatchSub: "批量多环境压力吞吐（B × K, T=20）",
      footer: "离线单文件生成（零外部 CDN / 零网络请求） · 纯 NumPy 闭环导出 · 数据严格读取自 docs/v5_sim2real_benchmark.json 与 docs/v6_multimodal_benchmark.json",
      frameWord: "帧",
      helpTitle: "键盘快捷键",
      shortcuts: [
        ["播放 / 暂停", "Space"], ["单步前后", "← / →"], ["快进 10 帧", "Shift + ←/→"],
        ["重置回放", "R"], ["跳至下次护盾介入", "N"], ["切换场景 1-8", "1 - 8"],
        ["动态行人模式", "G"], ["叠加 / 并排视图", "M"], ["历史轨迹", "T"],
        ["安全裕度圈", "A"], ["预测弧", "L"], ["MPPI 采样束", "F"],
        ["平滑参考路径", "S"], ["膨胀热力图", "I"], ["v6 局部栅格 HUD", "V"],
        ["60° 盲区演示", "O"], ["深浅色主题", "D"], ["帮助面板", "? / Esc"],
      ],
      sumHeadersLegacy: ["方案", "到达率", "无碰撞到达率", "均值路径长", "最大曲率（均值/最差）", "最小裕度（最差/均值）", "平滑耗时", "单拍耗时"],
      sumHeadersDyn: ["方案", "成功率(无碰)", "到达率", "碰撞率", "平均到达时间(全部/成功)", "平滑度(rad/s²)", "最小净距(最差/均值)", "护盾介入率", "单拍耗时(均值/P95)"],
      detHeadersLegacy: ["场景", "原始 DWA（总长 / 曲率 / 裕度）", "平滑 DWA（总长 / 曲率 / 裕度）", "原始 DWA", "平滑 DWA", "平滑耗时", "状态"],
      detHeadersDyn: ["场景", "DWA", "Smoothed+DWA", "GPU-MPPI", "PPO-v5+Shield", "PPO-v6+Shield", "v5 介入 / v6 介入", "v6 净距 / 时长"],
      detHeadersDyn3: ["场景", "DWA", "Smoothed + DWA", "GPU-MPPI", "MPPI 时长", "MPPI 最小净距", "MPPI 耗时"],
      s2rHeaders: ["方案", "成功率(无碰)", "到达率", "碰撞率", "超时率", "平滑度(rad/s²)", "最小净距(P5/均值)", "护盾介入率", "耗时(ms)"],
      occHeaders: ["遮挡条件", "丢点/盲区概率", "v5 成功率", "v6 成功率", "Δ成功率", "v5 碰撞率", "v6 碰撞率", "v5→v6 平滑度(rad/s²)", "v5→v6 均值净距(m)"],
      latHeaders: ["Batch Size", "FP32 延迟(ms)", "FP32 吞吐(inf/s)", "BF16 延迟(ms)", "BF16 吞吐(inf/s)"],
      scaleHeaders: ["Rollouts (K)", "CUDA Graph(ms)", "Graph P95(ms)", "Graph 吞吐(steps/s)", "轨迹步/s", "Eager(ms)", "CPU NumPy(ms)", "加速比(vs CPU)"],
      batchHeaders: ["并行环境 (B)", "Rollouts (K)", "CUDA Graph(ms)", "P95(ms)", "环境吞吐(steps/s)", "轨迹步吞吐(traj-steps/s)", "Eager(ms)", "峰值显存(MiB)"],
      kpiV5Clean: "PPO-v5 + Shield（干净 8 场景）",
      kpiV6Clean: "PPO-v6 + Shield（干净 8 场景）",
      kpiV6S2R: "v6 + Shield（1,000 局压测）",
      kpiV6Occ90: "90° 盲区 + 30% 丢点（300 局）",
      yes: "到达", no: "未达", hit: "碰撞", zeroHit: "零碰",
      dynNoData: "未内嵌 v3 动态轨迹",
      cardLegendDyn: "行人（箭头=速度）",
      cardLegendShield: "护盾介入脉冲",
      noShieldHit: "本场景未触发护盾介入",
    },
    en: {
      pageTitle: "Isaac Sweeper v6 · DWA / GPU-MPPI / PPO-v5 / PPO-v6 + Shield Viewer",
      skip: "Skip to content",
      splitOn: "Split View",
      splitOff: "Overlay View",
      themeLight: "Light Theme",
      themeDark: "Dark Theme",
      help: "Shortcuts",
      close: "Close",
      play: "Play",
      pause: "Pause",
      prev: "Prev",
      next: "Next",
      nextShield: "Next Shield Hit",
      reset: "Reset",
      trails: "Trails",
      margin: "Safety Margin",
      arc: "Pred Arc",
      mppiFan: "MPPI Rollout Fan",
      smoothPath: "Smoothed Path",
      inflation: "Inflation Heatmap",
      v6Ego: "v6 Ego Grid HUD",
      occ60: "60° Blind Wedge Demo",
      dynMode: "Dynamic Pedestrians (v3–v6 5-Way)",
      suiteLegacy: "Suite: Classic 6 Scenarios (Pure Pursuit / DWA / Smoothed + DWA)",
      suiteDyn: "Suite: Dynamic 8 Pedestrian Scenarios (DWA / Smoothed+DWA / GPU-MPPI / PPO-v5+Shield / PPO-v6+Shield)",
      suiteDyn3: "Suite: v3 Dynamic 8 Pedestrian Scenarios (DWA / Smoothed + DWA / GPU-MPPI)",
      overlayLegacy: "Overlay View (PP dashed / DWA cyan / Smoothed DWA emerald)",
      overlayDyn: "Dynamic Overlay (with shield pulse rings & intervention markers)",
      splitLeftLegacy: "Raw Polyline + DWA (Baseline)",
      splitRightLegacy: "Inflated Smoothed Path + DWA",
      splitLeftDyn: "Classic / Sampling: DWA · Smoothed DWA · GPU-MPPI",
      splitRightDyn: "RL + Shield: PPO-v5 · PPO-v6 (CNN+LiDAR)",
      splitLeftDyn3: "Smoothed + DWA (Static Snapshot)",
      splitRightDyn3: "GPU-MPPI (Rollout Fan + CV Pred)",
      plannerToggleLabel: "Layers:",
      kv: {
        v: "Linear v",
        w: "Angular w",
        clr: "Clearance",
        minClr: "Min Clr",
        tArr: "Time / Steps",
        ms: "Avg Time",
        st: "Status",
        shRate: "Shield Rate",
        nom: "Nom→Safe",
      },
      ok: "Safe Goal",
      col: "Collision",
      miss: "Timeout",
      shieldOn: "SHIELD ACTIVE",
      shieldHitCanvas: "SHIELD",
      egoTitle: "v6 Egocentric Perception HUD (Pure NumPy Closed-Loop Export)",
      egoGridTitle: "32×32 Dual-Channel Occupancy Grid (CNN Branch)",
      egoGridCap: "Forward [-1.2, +3.6] m · Lateral ±2.4 m · Cyan=Static · Magenta=Pedestrian Pred Heat",
      egoLidarTitle: "36-Ray Polar LiDAR + 60° Blind Sector Demo",
      egoLidarCap: "Range 3.5 m · Toggle '60° Blind Wedge Demo' to drop 6 front rays while CNN grid retains obstacles",
      egoLidarCapOn: "Blind wedge ON: 60° front LiDAR (6 rays) dropped → CNN grid still preserves pedestrian/walls",
      egoFramePrefix: "Synced frame",
      egoGridFallback: "nearest keyframe",
      egoNoData: "No v6 ego grid embedded for this scenario",
      tblTitle: "Summary & Per-Scenario Comparison (click row to jump)",
      v5v6Title: "v5/v6 Sim-to-Real & 90° Occlusion Robustness Benchmark",
      chartS2RTitle: "1,000-Ep Sim-to-Real Stress Success Rate (%)",
      chartOccTitle: "300-Ep LiDAR Dropout / Blind-Zone Ablation: v5 vs v6",
      chartClean: "Clean",
      chartDrop15: "15%+60°",
      chartDrop30: "30%+90°",
      v5v6CleanSub: "Clean 8 Dynamic Pedestrian Benchmark (merged v5 & v6 reports)",
      v5v6S2RSub: "v5 1,000-Ep Sim-to-Real Stress (±12% slip / 10% dropout / 0.035m noise / 1-step delay)",
      v6S2RSub: "v6 1,000-Ep Sim-to-Real + 60° Sector Occlusion (15% dropout / 50% prob 60° blind zone)",
      v6OccSub: "300-Ep LiDAR Dropout & Contiguous Blind-Zone Ablation (0% / 15%+60° / 30%+90°)",
      v6LatSub: "v6 RTX 5090 FP32 vs BF16 Inference Throughput & Pure NumPy Latency",
      gpuTitle: "RTX 5090 GPU 1 Measured MPPI Scaling & Throughput",
      gpuDynSub: "8 Dynamic Pedestrian Scenarios (DWA vs Smoothed + DWA vs GPU-MPPI)",
      gpuScaleSub: "Single-Env Rollout Scaling (B=1, T=20, CUDA Event timing)",
      gpuBatchSub: "Batched Multi-Env Stress Throughput (B × K, T=20)",
      footer: "Self-contained offline HTML (zero external CDN / zero network) · Pure NumPy closed-loop traces · Metrics loaded verbatim from docs/v5_sim2real_benchmark.json & docs/v6_multimodal_benchmark.json",
      frameWord: "Frame",
      helpTitle: "Keyboard Shortcuts",
      shortcuts: [
        ["Play / Pause", "Space"], ["Step ±1", "← / →"], ["Jump ±10", "Shift + ←/→"],
        ["Reset", "R"], ["Next Shield Hit", "N"], ["Scenario 1-8", "1 - 8"],
        ["Dynamic Mode", "G"], ["Overlay / Split", "M"], ["Trails", "T"],
        ["Safety Margin", "A"], ["Pred Arc", "L"], ["MPPI Fan", "F"],
        ["Smoothed Path", "S"], ["Inflation Layer", "I"], ["v6 Ego Grid HUD", "V"],
        ["60° Blind Demo", "O"], ["Theme", "D"], ["Help", "? / Esc"],
      ],
      sumHeadersLegacy: ["Planner", "Arrival Rate", "Collision-Free", "Mean Path Len", "Max Curvature (avg/worst)", "Min Clr (worst/avg)", "Smooth ms", "Step ms"],
      sumHeadersDyn: ["Planner", "Success (no hit)", "Arrival", "Collision", "Mean Time (all/safe)", "Smoothness (rad/s²)", "Min Clr (worst/avg)", "Shield Rate", "Step ms (avg/P95)"],
      detHeadersLegacy: ["Scenario", "Raw DWA (len / k / clr)", "Smoothed DWA (len / k / clr)", "Raw DWA", "Smoothed DWA", "Smooth ms", "Status"],
      detHeadersDyn: ["Scenario", "DWA", "Smoothed+DWA", "GPU-MPPI", "PPO-v5+Shield", "PPO-v6+Shield", "v5 / v6 Shield", "v6 Clr / Time"],
      detHeadersDyn3: ["Scenario", "DWA", "Smoothed + DWA", "GPU-MPPI", "MPPI Time", "MPPI Min Clr", "MPPI ms"],
      s2rHeaders: ["Planner", "Success (safe)", "Arrival", "Collision", "Timeout", "Smooth (rad/s²)", "Min Clr (P5/avg)", "Shield Rate", "Time (ms)"],
      occHeaders: ["Condition", "Drop / Occ", "v5 SR", "v6 SR", "Δ SR", "v5 Coll", "v6 Coll", "v5→v6 Smooth (rad/s²)", "v5→v6 Mean Clr (m)"],
      latHeaders: ["Batch Size", "FP32 (ms)", "FP32 (inf/s)", "BF16 (ms)", "BF16 (inf/s)"],
      scaleHeaders: ["Rollouts (K)", "CUDA Graph (ms)", "Graph P95 (ms)", "Graph (steps/s)", "traj-steps/s", "Eager (ms)", "CPU NumPy (ms)", "Speedup (vs CPU)"],
      batchHeaders: ["Envs (B)", "Rollouts (K)", "CUDA Graph (ms)", "P95 (ms)", "Env steps/s", "traj-steps/s", "Eager (ms)", "Peak VRAM (MiB)"],
      kpiV5Clean: "PPO-v5 + Shield (Clean 8)",
      kpiV6Clean: "PPO-v6 + Shield (Clean 8)",
      kpiV6S2R: "v6 + Shield (1,000-Ep Stress)",
      kpiV6Occ90: "90° Blind + 30% Drop (300-Ep)",
      yes: "Hit", no: "Miss", hit: "Coll", zeroHit: "Safe",
      dynNoData: "No v3 dynamic traces embedded",
      cardLegendDyn: "Pedestrians (vel arrow)",
      cardLegendShield: "Shield pulse",
      noShieldHit: "No shield interventions in this scenario",
    }
  };

  const state = {
    lang: "zh",
    dynamicMode: HAS_DYNAMIC,
    scenarioIdx: 0,
    frame: 0,
    playing: false,
    speed: 1,
    split: false,
    showTrails: true,
    showMargin: true,
    showArc: true,
    showMppiFan: true,
    showSmoothPath: true,
    showInflation: true,
    showV6Ego: true,
    showOcc60: false,
    visiblePlanners: {
      "DWA": true,
      "Smoothed + DWA": true,
      "GPU-MPPI": true,
      [PPO_V5_KEY]: true,
      [PPO_V6_KEY]: true,
    },
    theme: "dark",
    lastTick: 0,
    accum: 0,
    pulsePhase: 0,
    lastFocusBeforeModal: null,
  };

  try {
    const savedTheme = localStorage.getItem("dwa_viewer_theme");
    if (savedTheme === "light" || savedTheme === "dark") state.theme = savedTheme;
    const savedLang = localStorage.getItem("dwa_viewer_lang");
    if (savedLang === "en" || savedLang === "zh") state.lang = savedLang;
  } catch (_err) {}

  const el = {
    skip: document.getElementById("skip-link"),
    pageTitle: document.getElementById("page-title"),
    nav: document.getElementById("scenario-nav"),
    desc: document.getElementById("scenario-desc"),
    suiteHint: document.getElementById("suite-hint"),
    grid: document.getElementById("canvas-grid"),
    boxSecondary: document.getElementById("box-secondary"),
    stageLabelPrimary: document.getElementById("stage-label-primary"),
    stageLabelSecondary: document.getElementById("stage-label-secondary"),
    legendPrimary: document.getElementById("legend-primary"),
    legendSecondary: document.getElementById("legend-secondary"),
    plannerBar: document.getElementById("planner-bar"),
    cPrimary: document.getElementById("canvas-primary"),
    cSecondary: document.getElementById("canvas-secondary"),
    egoPanel: document.getElementById("ego-panel"),
    egoStatus: document.getElementById("ego-status"),
    cEgoGrid: document.getElementById("canvas-ego-grid"),
    cEgoLidar: document.getElementById("canvas-ego-lidar"),
    egoGridCap: document.getElementById("ego-grid-cap"),
    egoLidarCap: document.getElementById("ego-lidar-cap"),
    telemetryGrid: document.getElementById("telemetry-grid"),
    btnLang: document.getElementById("btn-lang"),
    btnPlay: document.getElementById("btn-play"),
    btnPrev: document.getElementById("btn-prev"),
    btnNext: document.getElementById("btn-next"),
    btnNextShield: document.getElementById("btn-next-shield"),
    btnReset: document.getElementById("btn-reset"),
    btnMode: document.getElementById("btn-mode"),
    btnTheme: document.getElementById("btn-theme"),
    btnHelp: document.getElementById("btn-help"),
    btnCloseHelp: document.getElementById("btn-close-help"),
    selSpeed: document.getElementById("sel-speed"),
    scrubber: document.getElementById("scrubber"),
    tickMarks: document.getElementById("tick-marks"),
    timeReadout: document.getElementById("time-readout"),
    frameReadout: document.getElementById("frame-readout"),
    tglDynMode: document.getElementById("tgl-dynamic-mode"),
    tglTrails: document.getElementById("tgl-trails"),
    tglMargin: document.getElementById("tgl-margin"),
    tglArc: document.getElementById("tgl-arc"),
    tglMppiFan: document.getElementById("tgl-mppi-fan"),
    tglSmoothPath: document.getElementById("tgl-smooth-path"),
    tglInflation: document.getElementById("tgl-inflation"),
    tglV6Ego: document.getElementById("tgl-v6-ego"),
    tglOcc60: document.getElementById("tgl-occ60"),
    summaryHead: document.getElementById("summary-head"),
    summaryBody: document.getElementById("summary-body"),
    detailHead: document.getElementById("detail-head"),
    detailBody: document.getElementById("detail-body"),
    v5v6Panel: document.getElementById("v5v6-panel"),
    v5v6Banner: document.getElementById("v5v6-banner"),
    v5v6Kpis: document.getElementById("v5v6-kpis"),
    chartS2RWrap: document.getElementById("chart-s2r-wrap"),
    chartOccWrap: document.getElementById("chart-occ-wrap"),
    v5v6CleanNote: document.getElementById("v5v6-clean-note"),
    v5v6CleanHead: document.getElementById("v5v6-clean-head"),
    v5v6CleanBody: document.getElementById("v5v6-clean-body"),
    v5v6S2RNote: document.getElementById("v5v6-s2r-note"),
    v5v6S2RHead: document.getElementById("v5v6-s2r-head"),
    v5v6S2RBody: document.getElementById("v5v6-s2r-body"),
    v6S2RNote: document.getElementById("v6-s2r-note"),
    v6S2RHead: document.getElementById("v6-s2r-head"),
    v6S2RBody: document.getElementById("v6-s2r-body"),
    v6OccHead: document.getElementById("v6-occ-head"),
    v6OccBody: document.getElementById("v6-occ-body"),
    v6LatNote: document.getElementById("v6-lat-note"),
    v6LatHead: document.getElementById("v6-lat-head"),
    v6LatBody: document.getElementById("v6-lat-body"),
    gpuPanel: document.getElementById("gpu-panel"),
    gpuBanner: document.getElementById("gpu-banner"),
    gpuDynHead: document.getElementById("gpu-dyn-head"),
    gpuDynBody: document.getElementById("gpu-dyn-body"),
    gpuScaleHead: document.getElementById("gpu-scale-head"),
    gpuScaleBody: document.getElementById("gpu-scale-body"),
    gpuBatchHead: document.getElementById("gpu-batch-head"),
    gpuBatchBody: document.getElementById("gpu-batch-body"),
    live: document.getElementById("live-region"),
    modal: document.getElementById("help-modal"),
    shortcutList: document.getElementById("shortcut-list"),
  };

  function tr() { return I18N[state.lang]; }
  function announce(msg) {
    el.live.textContent = "";
    window.setTimeout(() => { el.live.textContent = msg; }, 20);
  }
  function cssVar(name) { return getComputedStyle(document.documentElement).getPropertyValue(name).trim(); }
  function activeScenarios() { return (state.dynamicMode && HAS_DYNAMIC) ? DYN_SCENARIOS : LEGACY_SCENARIOS; }
  function currentScenario() {
    const list = activeScenarios();
    return list[Math.min(state.scenarioIdx, list.length - 1)];
  }
  function scenarioDynKeys(sc) {
    return ALL_DYN_ORDER.filter((k) => sc && sc.runs && Boolean(sc.runs[k]));
  }
  function hasPpoRuns(sc) {
    return Boolean(sc && sc.runs && (sc.runs[PPO_V5_KEY] || sc.runs[PPO_V6_KEY]));
  }
  function activeKeys() {
    if (state.dynamicMode && HAS_DYNAMIC) return scenarioDynKeys(currentScenario());
    return ["Pure Pursuit", "DWA", "Smoothed + DWA"];
  }
  function maxFrames(sc) {
    const ks = (state.dynamicMode && HAS_DYNAMIC) ? scenarioDynKeys(sc) : ["Pure Pursuit", "DWA", "Smoothed + DWA"];
    return Math.max(...ks.map((k) => sc.runs[k] ? sc.runs[k].frames.length : 0), 1);
  }
  function frameAt(run, idx) {
    return run.frames[Math.min(idx, run.frames.length - 1)];
  }
  function isShieldedFrame(f) {
    return Boolean(f && (f.shield_intervened === true || f.sh === 1));
  }
  function colorInfoFor(runName) {
    if (runName === "Pure Pursuit") return [cssVar("--pp"), true, "dot-pp"];
    if (runName === "DWA") return [cssVar("--dwa"), false, "dot-dwa"];
    if (runName === "Smoothed + DWA") return [cssVar("--smdwa"), false, "dot-smdwa"];
    if (runName === "GPU-MPPI") return [cssVar("--mppi"), false, "dot-mppi"];
    if (runName === PPO_V5_KEY) return [cssVar("--ppov5"), false, "dot-ppov5"];
    if (runName === PPO_V6_KEY) return [cssVar("--ppov6"), false, "dot-ppov6"];
    return [cssVar("--dwa"), false, "dot-dwa"];
  }
  function decodeBase64Bytes(b64) {
    const bin = atob(b64);
    const out = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
    return out;
  }
  function latestFieldFrame(run, idx, field) {
    if (!run || !run.frames || !run.frames.length) return null;
    const lim = Math.min(idx, run.frames.length - 1);
    for (let k = lim; k >= 0; k--) {
      if (run.frames[k][field]) return { frame: run.frames[k], index: k };
    }
    return null;
  }
  function obsAt(sc, idx) {
    if (sc.dyn_obs && sc.dyn_obs.length > 0) {
      return sc.dyn_obs[Math.min(idx, sc.dyn_obs.length - 1)] || [];
    }
    const refRun = sc.runs["GPU-MPPI"] || sc.runs[PPO_V6_KEY] || sc.runs["DWA"] || sc.runs["Smoothed + DWA"];
    if (!refRun) return [];
    const rf = frameAt(refRun, idx);
    return (rf && rf.obs) ? rf.obs : [];
  }

  function buildPlannerToggleBar() {
    const dyn = state.dynamicMode && HAS_DYNAMIC;
    const sc = currentScenario();
    const ks = dyn ? scenarioDynKeys(sc) : [];
    if (!dyn || ks.length <= 3) {
      el.plannerBar.hidden = true;
      return;
    }
    el.plannerBar.hidden = false;
    el.plannerBar.textContent = "";
    const lbl = document.createElement("span");
    lbl.style.fontSize = "0.79rem";
    lbl.style.color = "var(--text-muted)";
    lbl.style.fontWeight = "600";
    lbl.textContent = tr().plannerToggleLabel;
    el.plannerBar.appendChild(lbl);
    ks.forEach((k) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "chip chip-sm planner-pill";
      btn.setAttribute("data-planner", k);
      const vis = state.visiblePlanners[k] !== false;
      btn.setAttribute("aria-pressed", String(vis));
      const dot = document.createElement("i");
      dot.className = "dot " + colorInfoFor(k)[2];
      btn.appendChild(dot);
      btn.appendChild(document.createTextNode(k));
      btn.addEventListener("click", () => {
        state.visiblePlanners[k] = !(state.visiblePlanners[k] !== false);
        btn.setAttribute("aria-pressed", String(state.visiblePlanners[k]));
        draw();
      });
      el.plannerBar.appendChild(btn);
    });
  }

  function buildTelemetryCards() {
    const keys = activeKeys();
    const isFive = keys.length > 3;
    el.telemetryGrid.classList.toggle("five", isFive);
    el.telemetryGrid.textContent = "";
    const t = tr();
    keys.forEach((k, idx) => {
      const card = document.createElement("div");
      card.className = "tel-card";
      card.id = "tel-card-" + idx;

      const title = document.createElement("div");
      title.className = "tel-title";
      const tName = document.createElement("span");
      tName.className = "tel-title-name";
      const dot = document.createElement("i");
      dot.className = "dot " + colorInfoFor(k)[2];
      const nameTxt = document.createElement("span");
      nameTxt.id = "card" + idx + "-title";
      nameTxt.textContent = k;
      tName.appendChild(dot);
      tName.appendChild(nameTxt);

      const badge = document.createElement("span");
      badge.className = "badge";
      badge.id = "c" + idx + "-badge";
      badge.textContent = "--";
      title.appendChild(tName);
      title.appendChild(badge);
      card.appendChild(title);

      const isPpo = (k === PPO_V5_KEY || k === PPO_V6_KEY);
      const fields = [
        [t.kv.v, "c" + idx + "-v"],
        [t.kv.w, "c" + idx + "-w"],
        [t.kv.clr, "c" + idx + "-clr"],
        [t.kv.minClr, "c" + idx + "-min-clr"],
        [t.kv.tArr, "c" + idx + "-extra"],
        [idx === 0 && !state.dynamicMode ? t.kv.ms : (isPpo ? t.kv.shRate : t.kv.st), "c" + idx + "-aux"],
      ];
      const kv = document.createElement("div");
      kv.className = "kv";
      fields.forEach(([label, id]) => {
        const box = document.createElement("div");
        const sp = document.createElement("span");
        sp.textContent = label;
        const st = document.createElement("strong");
        st.id = id;
        st.textContent = "--";
        box.appendChild(sp);
        box.appendChild(st);
        kv.appendChild(box);
      });
      card.appendChild(kv);

      if (isPpo) {
        const shNote = document.createElement("div");
        shNote.id = "c" + idx + "-shnote";
        shNote.style.fontSize = "0.72rem";
        shNote.style.color = "var(--text-muted)";
        shNote.style.marginTop = "6px";
        shNote.style.fontVariantNumeric = "tabular-nums";
        shNote.textContent = "";
        card.appendChild(shNote);
      }

      el.telemetryGrid.appendChild(card);
    });
  }

  function applyTexts() {
    const t = tr();
    const dyn = state.dynamicMode && HAS_DYNAMIC;
    const sc = currentScenario();
    const ppo = hasPpoRuns(sc);
    document.documentElement.lang = state.lang === "zh" ? "zh-CN" : "en";
    document.title = t.pageTitle;
    el.skip.textContent = t.skip;
    el.pageTitle.textContent = t.pageTitle;
    el.btnLang.textContent = state.lang === "zh" ? "EN" : "中文";
    document.getElementById("lbl-mode").textContent = state.split ? t.splitOff : t.splitOn;
    document.getElementById("lbl-theme").textContent = state.theme === "light" ? t.themeDark : t.themeLight;
    document.getElementById("lbl-help").textContent = t.help;
    document.getElementById("btn-close-help").textContent = t.close;
    document.getElementById("lbl-play").textContent = state.playing ? t.pause : t.play;
    document.getElementById("lbl-prev").textContent = t.prev;
    document.getElementById("lbl-next").textContent = t.next;
    document.getElementById("lbl-next-shield").textContent = t.nextShield;
    document.getElementById("lbl-reset").textContent = t.reset;
    document.getElementById("lbl-trails").textContent = t.trails;
    document.getElementById("lbl-margin").textContent = t.margin;
    document.getElementById("lbl-arc").textContent = t.arc;
    document.getElementById("lbl-mppi-fan").textContent = t.mppiFan;
    document.getElementById("lbl-smooth-path").textContent = t.smoothPath;
    document.getElementById("lbl-inflation").textContent = t.inflation;
    document.getElementById("lbl-v6-ego").textContent = t.v6Ego;
    document.getElementById("lbl-occ60").textContent = t.occ60;
    document.getElementById("lbl-dyn-mode").textContent = t.dynMode;
    document.getElementById("ego-title").textContent = t.egoTitle;
    document.getElementById("ego-grid-title").textContent = t.egoGridTitle;
    el.egoGridCap.textContent = t.egoGridCap;
    document.getElementById("ego-lidar-title").textContent = t.egoLidarTitle;
    el.egoLidarCap.textContent = state.showOcc60 ? t.egoLidarCapOn : t.egoLidarCap;
    document.getElementById("tbl-card-title").textContent = t.tblTitle;
    document.getElementById("v5v6-panel-title").textContent = t.v5v6Title;
    document.getElementById("chart-s2r-title").textContent = t.chartS2RTitle;
    document.getElementById("chart-occ-title").textContent = t.chartOccTitle;
    document.getElementById("v5v6-clean-sub").textContent = t.v5v6CleanSub;
    document.getElementById("v5v6-s2r-sub").textContent = t.v5v6S2RSub;
    document.getElementById("v6-s2r-sub").textContent = t.v6S2RSub;
    document.getElementById("v6-occ-sub").textContent = t.v6OccSub;
    document.getElementById("v6-lat-sub").textContent = t.v6LatSub;
    document.getElementById("gpu-panel-title").textContent = t.gpuTitle;
    document.getElementById("gpu-dyn-sub").textContent = t.gpuDynSub;
    document.getElementById("gpu-scale-sub").textContent = t.gpuScaleSub;
    document.getElementById("gpu-batch-sub").textContent = t.gpuBatchSub;
    document.getElementById("footer-txt").textContent = t.footer;
    document.getElementById("help-title").textContent = t.helpTitle;
    el.suiteHint.textContent = dyn ? (ppo ? t.suiteDyn : t.suiteDyn3) : t.suiteLegacy;
    el.tglDynMode.disabled = !HAS_DYNAMIC;
    el.tglDynMode.setAttribute("aria-pressed", String(dyn));
    el.tglV6Ego.hidden = !(dyn && ppo);
    el.tglOcc60.hidden = !(dyn && ppo);
    el.btnNextShield.hidden = !(dyn && ppo);
    if (!HAS_DYNAMIC) el.suiteHint.textContent += " · (" + t.dynNoData + ")";

    el.shortcutList.textContent = "";
    t.shortcuts.forEach(([label, key]) => {
      const row = document.createElement("div");
      const s = document.createElement("span"); s.textContent = label;
      const k = document.createElement("span"); k.className = "kbd"; k.textContent = key;
      row.appendChild(s); row.appendChild(k);
      el.shortcutList.appendChild(row);
    });

    updateStageHeaders();
    buildPlannerToggleBar();
    buildTelemetryCards();
    buildTablesAndNav();
    buildV5V6Panel();
    buildGpuPanel();
  }

  function updateStageHeaders() {
    const t = tr();
    const dyn = state.dynamicMode && HAS_DYNAMIC;
    const sc = currentScenario();
    const ppo = hasPpoRuns(sc);
    if (state.split) {
      el.stageLabelPrimary.textContent = dyn ? (ppo ? t.splitLeftDyn : t.splitLeftDyn3) : t.splitLeftLegacy;
      el.stageLabelSecondary.textContent = dyn ? (ppo ? t.splitRightDyn : t.splitRightDyn3) : t.splitRightLegacy;
    } else {
      el.stageLabelPrimary.textContent = dyn ? t.overlayDyn : t.overlayLegacy;
    }
    const items = dyn
      ? scenarioDynKeys(sc).map((k) => [colorInfoFor(k)[2], k]).concat([["dot-col", t.cardLegendDyn]])
      : [["dot-pp", "Pure Pursuit"], ["dot-dwa", "DWA"], ["dot-smdwa", "Smoothed + DWA"], ["dot-col", t.col]];
    if (dyn && ppo) items.push(["dot-shield", t.cardLegendShield]);
    el.legendPrimary.textContent = "";
    items.forEach(([cls, label]) => {
      const sp = document.createElement("span");
      const dot = document.createElement("i"); dot.className = "dot " + cls;
      sp.appendChild(dot); sp.appendChild(document.createTextNode(label));
      el.legendPrimary.appendChild(sp);
    });
    el.legendSecondary.textContent = "";
    const secItems = dyn
      ? (ppo ? [["dot-ppov5", "PPO-v5+Shield"], ["dot-ppov6", "PPO-v6+Shield"], ["dot-shield", t.cardLegendShield]] : [["dot-mppi", "GPU-MPPI + Fan"]])
      : [["dot-smdwa", "Smoothed + DWA"]];
    secItems.forEach(([cls, label]) => {
      const sp = document.createElement("span");
      const sd = document.createElement("i"); sd.className = "dot " + cls;
      sp.appendChild(sd); sp.appendChild(document.createTextNode(label));
      el.legendSecondary.appendChild(sp);
    });
  }

  function applyTheme() {
    document.documentElement.setAttribute("data-theme", state.theme);
    const isLight = state.theme === "light";
    el.btnTheme.setAttribute("aria-pressed", String(isLight));
    document.getElementById("lbl-theme").textContent = isLight ? tr().themeDark : tr().themeLight;
    try { localStorage.setItem("dwa_viewer_theme", state.theme); } catch (_err) {}
    buildV5V6Panel();
    draw();
  }

  function computeBounds(sc) {
    if (sc.name === "static_furniture" || sc.name === "furniture_with_ped") {
      return { minX: -4.2, maxX: 4.2, minY: -4.2, maxY: 4.2 };
    }
    let minX = sc.goal[0], maxX = sc.goal[0], minY = sc.goal[1], maxY = sc.goal[1];
    sc.path.forEach((pt) => {
      minX = Math.min(minX, pt[0]); maxX = Math.max(maxX, pt[0]);
      minY = Math.min(minY, pt[1]); maxY = Math.max(maxY, pt[1]);
    });
    activeKeys().forEach((name) => {
      if (!sc.runs[name]) return;
      sc.runs[name].frames.forEach((f) => {
        minX = Math.min(minX, f.p[0]); maxX = Math.max(maxX, f.p[0]);
        minY = Math.min(minY, f.p[1]); maxY = Math.max(maxY, f.p[1]);
      });
    });
    const pad = 1.15;
    return { minX: minX - pad, maxX: maxX + pad, minY: minY - pad, maxY: maxY + pad };
  }

  function prepCanvas(canvas) {
    const rect = canvas.getBoundingClientRect();
    const w = Math.max(200, Math.round(rect.width));
    const h = Math.max(180, Math.round(rect.height));
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    if (canvas.width !== w * dpr || canvas.height !== h * dpr) {
      canvas.width = w * dpr;
      canvas.height = h * dpr;
    }
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { ctx, w, h };
  }

  function makeMapper(bounds, w, h) {
    const bw = Math.max(0.5, bounds.maxX - bounds.minX);
    const bh = Math.max(0.5, bounds.maxY - bounds.minY);
    const scale = Math.min((w - 28) / bw, (h - 28) / bh);
    const cx = (bounds.minX + bounds.maxX) * 0.5;
    const cy = (bounds.minY + bounds.maxY) * 0.5;
    return { scale, x: (wx) => w * 0.5 + (wx - cx) * scale, y: (wy) => h * 0.5 - (wy - cy) * scale };
  }

  function drawSceneOnCanvas(canvas, rawKeys) {
    const sc = currentScenario();
    const keys = rawKeys.filter((k) => !state.dynamicMode || state.visiblePlanners[k] !== false);
    const { ctx, w, h } = prepCanvas(canvas);
    const bounds = computeBounds(sc);
    const map = makeMapper(bounds, w, h);

    ctx.fillStyle = cssVar("--canvas-bg");
    ctx.fillRect(0, 0, w, h);

    // 膨胀代价层热力图
    const cm = state.showInflation ? COSTMAPS[sc.costmap_id] : null;
    if (cm && cm.grid) {
      const cellPx = cm.resolution * map.scale;
      for (let j = 0; j < cm.height; j++) {
        const row = cm.grid[j];
        const py = map.y(cm.origin_y + (j + 1) * cm.resolution);
        if (py + cellPx < 0 || py > h) continue;
        for (let i = 0; i < cm.width; i++) {
          const val = row[i];
          if (val <= 1 || val >= 100) continue;
          const px = map.x(cm.origin_x + i * cm.resolution);
          if (px + cellPx < 0 || px > w) continue;
          const alpha = Math.min(0.42, (val / 100) * 0.40);
          ctx.fillStyle = val >= 98
            ? "rgba(251, 113, 133, " + (alpha + 0.14).toFixed(3) + ")"
            : (val >= 45 ? "rgba(245, 158, 11, " + alpha.toFixed(3) + ")" : "rgba(56, 189, 248, " + alpha.toFixed(3) + ")");
          ctx.fillRect(px, py, cellPx + 0.5, cellPx + 0.5);
        }
      }
    }

    // 网格
    ctx.strokeStyle = cssVar("--grid");
    ctx.lineWidth = 1;
    ctx.beginPath();
    for (let gx = Math.floor(bounds.minX * 2) / 2; gx <= bounds.maxX; gx += 0.5) {
      const px = map.x(gx); ctx.moveTo(px, 0); ctx.lineTo(px, h);
    }
    for (let gy = Math.floor(bounds.minY * 2) / 2; gy <= bounds.maxY; gy += 0.5) {
      const py = map.y(gy); ctx.moveTo(0, py); ctx.lineTo(w, py);
    }
    ctx.stroke();

    // 墙壁
    ctx.fillStyle = cssVar("--wall");
    WALLS.forEach((b) => {
      ctx.fillRect(map.x(b[0]), map.y(b[3]), (b[1] - b[0]) * map.scale, (b[3] - b[2]) * map.scale);
    });

    // 原始折线参考路径
    ctx.save();
    ctx.strokeStyle = cssVar("--text-muted");
    ctx.globalAlpha = 0.48;
    ctx.setLineDash([5, 5]);
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    sc.path.forEach((pt, i) => {
      if (i === 0) ctx.moveTo(map.x(pt[0]), map.y(pt[1]));
      else ctx.lineTo(map.x(pt[0]), map.y(pt[1]));
    });
    ctx.stroke();
    ctx.restore();

    // 平滑参考路径
    if (state.showSmoothPath && sc.smoothed_path && sc.smoothed_path.length > 1) {
      ctx.save();
      ctx.strokeStyle = cssVar("--smdwa");
      ctx.globalAlpha = 0.68;
      ctx.setLineDash([2, 3]);
      ctx.lineWidth = 1.9;
      ctx.beginPath();
      sc.smoothed_path.forEach((pt, i) => {
        if (i === 0) ctx.moveTo(map.x(pt[0]), map.y(pt[1]));
        else ctx.lineTo(map.x(pt[0]), map.y(pt[1]));
      });
      ctx.stroke();
      ctx.restore();
    }

    // 目标圈
    const goalR = META.goal_tol * map.scale;
    ctx.save();
    ctx.strokeStyle = cssVar("--ok");
    ctx.fillStyle = cssVar("--ok");
    ctx.globalAlpha = 0.16;
    ctx.beginPath();
    ctx.arc(map.x(sc.goal[0]), map.y(sc.goal[1]), goalR, 0, Math.PI * 2);
    ctx.fill();
    ctx.globalAlpha = 0.9; ctx.lineWidth = 2; ctx.stroke();
    ctx.restore();

    // 障碍物与动态行人（优先读取共享 dyn_obs 保证任意帧都有完整速度箭头）
    obsAt(sc, state.frame).forEach((ob) => {
      if (ob.length === 4) {
        ctx.save();
        ctx.fillStyle = cssVar("--obs");
        ctx.globalAlpha = 0.85;
        ctx.fillRect(map.x(ob[0]), map.y(ob[3]), (ob[1] - ob[0]) * map.scale, (ob[3] - ob[2]) * map.scale);
        ctx.restore();
      } else if (ob.length === 3 || ob.length === 5) {
        const cx = map.x(ob[0]), cy = map.y(ob[1]), rPx = ob[2] * map.scale;
        ctx.save();
        ctx.fillStyle = cssVar("--danger");
        ctx.globalAlpha = 0.25;
        ctx.beginPath(); ctx.arc(cx, cy, rPx, 0, Math.PI * 2); ctx.fill();
        ctx.globalAlpha = 0.95;
        ctx.strokeStyle = cssVar("--danger"); ctx.lineWidth = 2; ctx.stroke();
        if (ob.length === 5 && Math.hypot(ob[3], ob[4]) > 0.02) {
          const tipX = map.x(ob[0] + ob[3] * 0.95);
          const tipY = map.y(ob[1] + ob[4] * 0.95);
          const ang = Math.atan2(tipY - cy, tipX - cx);
          ctx.beginPath(); ctx.moveTo(cx, cy); ctx.lineTo(tipX, tipY); ctx.stroke();
          ctx.beginPath();
          ctx.moveTo(tipX, tipY);
          ctx.lineTo(tipX - 7 * Math.cos(ang - 0.5), tipY - 7 * Math.sin(ang - 0.5));
          ctx.moveTo(tipX, tipY);
          ctx.lineTo(tipX - 7 * Math.cos(ang + 0.5), tipY - 7 * Math.sin(ang + 0.5));
          ctx.stroke();
        }
        ctx.restore();
      }
    });

    // MPPI 并行采样束（抽样帧回退最近关键帧，确保画面连续不闪烁）
    if (state.showMppiFan && keys.includes("GPU-MPPI") && sc.runs["GPU-MPPI"]) {
      const mInfo = latestFieldFrame(sc.runs["GPU-MPPI"], state.frame, "fan");
      const fan = mInfo && mInfo.frame && mInfo.frame.fan;
      if (fan && fan.length > 0 && Math.abs(state.frame - mInfo.index) <= 2) {
        fan.forEach((trj) => {
          if (!trj.pts || trj.pts.length < 2) return;
          ctx.save();
          if (trj.safe) {
            ctx.strokeStyle = cssVar("--mppi");
            ctx.globalAlpha = 0.13 + 0.48 * trj.w;
            ctx.lineWidth = 1.0 + 1.7 * trj.w;
          } else {
            ctx.strokeStyle = cssVar("--danger");
            ctx.globalAlpha = 0.15;
            ctx.lineWidth = 0.9;
            ctx.setLineDash([3, 3]);
          }
          ctx.beginPath();
          trj.pts.forEach((pt, idx) => {
            if (idx === 0) ctx.moveTo(map.x(pt[0]), map.y(pt[1]));
            else ctx.lineTo(map.x(pt[0]), map.y(pt[1]));
          });
          ctx.stroke();
          ctx.restore();
        });
      }
    }

    // 在 v6 车体前方绘制 60° 盲区演示扇形（仅在开启「60° 盲区演示」时显示）
    if (state.showOcc60 && keys.includes(PPO_V6_KEY) && sc.runs[PPO_V6_KEY]) {
      const vf = frameAt(sc.runs[PPO_V6_KEY], state.frame);
      const halfRad = (OCC_META.occ_deg * Math.PI / 180) * 0.5;
      const sx = map.x(vf.p[0]), sy = map.y(vf.p[1]);
      const rrWedge = Math.min(OCC_META.max_lidar_range, 2.2) * map.scale;
      ctx.save();
      ctx.fillStyle = "rgba(255, 77, 109, 0.15)";
      ctx.strokeStyle = cssVar("--shield");
      ctx.setLineDash([5, 4]);
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      ctx.moveTo(sx, sy);
      ctx.arc(sx, sy, rrWedge, -(vf.p[2] + halfRad), -(vf.p[2] - halfRad), false);
      ctx.closePath();
      ctx.fill();
      ctx.stroke();
      ctx.restore();
    }

    const shieldCol = cssVar("--shield");
    const shieldPulse = REDUCED_MOTION ? 0.5 : (0.5 + 0.5 * Math.sin(state.pulsePhase));

    keys.forEach((runName) => {
      const run = sc.runs[runName];
      if (!run) return;
      const [color, dashed] = colorInfoFor(runName);
      const f = frameAt(run, state.frame);
      const isPpo = (runName === PPO_V5_KEY || runName === PPO_V6_KEY);

      if (state.showTrails) {
        ctx.save();
        ctx.strokeStyle = color;
        ctx.lineWidth = dashed ? 2.2 : (isPpo ? 3.2 : 2.6);
        if (dashed) ctx.setLineDash([7, 5]);
        ctx.beginPath();
        const limit = Math.min(state.frame, run.frames.length - 1);
        for (let k = 0; k <= limit; k++) {
          const p = run.frames[k].p;
          if (k === 0) ctx.moveTo(map.x(p[0]), map.y(p[1]));
          else ctx.lineTo(map.x(p[0]), map.y(p[1]));
        }
        ctx.stroke();
        ctx.restore();

        // 在轨迹上高亮标注每一次安全护盾介入位置
        if (isPpo) {
          ctx.save();
          for (let k = 0; k <= limit; k++) {
            const fk = run.frames[k];
            if (!isShieldedFrame(fk)) continue;
            const px = map.x(fk.p[0]), py = map.y(fk.p[1]);
            ctx.fillStyle = shieldCol;
            ctx.globalAlpha = 0.25;
            ctx.beginPath(); ctx.arc(px, py, 8.5, 0, Math.PI * 2); ctx.fill();
            ctx.globalAlpha = 0.95;
            ctx.strokeStyle = shieldCol;
            ctx.lineWidth = 1.6;
            ctx.beginPath(); ctx.arc(px, py, 4.8, 0, Math.PI * 2); ctx.stroke();
            ctx.fillStyle = "#ffffff";
            ctx.beginPath(); ctx.arc(px, py, 2.0, 0, Math.PI * 2); ctx.fill();
          }
          ctx.restore();
        }
      }

      if (state.showArc && f.arc && f.arc.length > 1) {
        ctx.save();
        ctx.strokeStyle = color;
        ctx.globalAlpha = 0.65;
        ctx.lineWidth = 2.0;
        ctx.beginPath();
        f.arc.forEach((pt, idx) => {
          if (idx === 0) ctx.moveTo(map.x(pt[0]), map.y(pt[1]));
          else ctx.lineTo(map.x(pt[0]), map.y(pt[1]));
        });
        ctx.stroke();
        ctx.restore();
      }

      const rx = map.x(f.p[0]), ry = map.y(f.p[1]), rr = META.robot_radius * map.scale;
      if (state.showMargin) {
        ctx.save();
        ctx.strokeStyle = f.clr <= 0 ? cssVar("--danger") : color;
        ctx.globalAlpha = f.clr <= 0 ? 0.9 : 0.34;
        ctx.lineWidth = f.clr <= 0 ? 2.5 : 1.3;
        ctx.setLineDash([4, 4]);
        ctx.beginPath();
        ctx.arc(rx, ry, (META.robot_radius + META.safety_margin) * map.scale, 0, Math.PI * 2);
        ctx.stroke();
        ctx.restore();
      }

      // 护盾实时介入脉冲环（shield_intervened=true 时触发）
      const activeShield = isShieldedFrame(f);
      if (activeShield) {
        ctx.save();
        const r1 = rr + 7 + 9 * shieldPulse;
        const r2 = rr + 14 + 13 * shieldPulse;
        ctx.strokeStyle = shieldCol;
        ctx.lineWidth = 2.6;
        ctx.globalAlpha = 0.95 - 0.35 * shieldPulse;
        ctx.beginPath(); ctx.arc(rx, ry, r1, 0, Math.PI * 2); ctx.stroke();
        ctx.lineWidth = 1.6;
        ctx.globalAlpha = 0.60 - 0.35 * shieldPulse;
        ctx.setLineDash([6, 4]);
        ctx.beginPath(); ctx.arc(rx, ry, r2, 0, Math.PI * 2); ctx.stroke();
        ctx.setLineDash([]);
        ctx.fillStyle = shieldCol;
        ctx.globalAlpha = 0.96;
        const lbl = tr().shieldHitCanvas;
        ctx.font = "700 10px -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif";
        const tw = ctx.measureText(lbl).width;
        const bx = rx - tw * 0.5 - 5, by = ry - rr - 26;
        ctx.fillRect(bx, by, tw + 10, 16);
        ctx.fillStyle = "#ffffff";
        ctx.fillText(lbl, bx + 5, by + 11.5);
        ctx.restore();
      }

      ctx.save();
      ctx.fillStyle = f.clr <= 0 ? cssVar("--danger") : color;
      ctx.strokeStyle = activeShield ? shieldCol : "#ffffff";
      ctx.lineWidth = activeShield ? 2.6 : 1.6;
      ctx.beginPath(); ctx.arc(rx, ry, rr, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(rx, ry);
      ctx.lineTo(rx + Math.cos(f.p[2]) * rr * 1.15, ry - Math.sin(f.p[2]) * rr * 1.15);
      ctx.strokeStyle = (runName === PPO_V6_KEY && state.theme === "dark") ? "#0f172a" : "#ffffff";
      ctx.lineWidth = 2.2;
      ctx.stroke();
      ctx.restore();
    });
  }

  function drawV6EgoHud() {
    const dyn = state.dynamicMode && HAS_DYNAMIC;
    const sc = currentScenario();
    const v6Run = sc && sc.runs && sc.runs[PPO_V6_KEY];
    const shouldShow = dyn && state.showV6Ego && Boolean(v6Run);
    el.egoPanel.hidden = !shouldShow;
    if (!shouldShow) return;

    const t = tr();
    const gInfo = latestFieldFrame(v6Run, state.frame, "g");
    const lInfo = latestFieldFrame(v6Run, state.frame, "ld");
    el.egoLidarCap.textContent = state.showOcc60 ? t.egoLidarCapOn : t.egoLidarCap;

    if (!gInfo) {
      el.egoStatus.textContent = t.egoNoData;
      return;
    }
    const syncTag = gInfo.index === state.frame
      ? (t.egoFramePrefix + " #" + state.frame)
      : (t.egoFramePrefix + " #" + state.frame + " (" + t.egoGridFallback + " #" + gInfo.index + ")");
    el.egoStatus.textContent = syncTag;

    // 1) 解码并绘制 32×32 双通道占据栅格（航向朝上：row=前向+X, col=左向+Y）
    const gCtx = el.cEgoGrid.getContext("2d");
    const gw = el.cEgoGrid.width, gh = el.cEgoGrid.height;
    const gs = OCC_META.grid_size || 32;
    const cell = gw / gs;
    gCtx.fillStyle = "#070d1a";
    gCtx.fillRect(0, 0, gw, gh);

    const bytes = decodeBase64Bytes(gInfo.frame.g);
    const ch0 = new Float32Array(gs * gs);
    const ch1 = new Float32Array(gs * gs);
    for (let i = 0; i + 1 < bytes.length; i += 2) {
      const packed = bytes[i] | (bytes[i + 1] << 8);
      const val = (packed & 0x0f) / 15.0;
      const flat = packed >> 4;
      if (flat < gs * gs) ch0[flat] = val;
      else if (flat < 2 * gs * gs) ch1[flat - gs * gs] = val;
    }
    for (let r = 0; r < gs; r++) {
      // 航向朝上：row 越大（越靠前）画在越上方
      const py = (gs - 1 - r) * cell;
      for (let c = 0; c < gs; c++) {
        // col 越大（+Y 左侧）画在越左侧
        const px = (gs - 1 - c) * cell;
        const sVal = ch0[r * gs + c];
        const dVal = ch1[r * gs + c];
        if (sVal > 0.01 || dVal > 0.01) {
          const R = Math.min(255, Math.round(sVal * 56 + dVal * 255));
          const G = Math.min(255, Math.round(sVal * 189 + dVal * 77));
          const B = Math.min(255, Math.round(sVal * 248 + dVal * 136));
          gCtx.fillStyle = "rgb(" + R + "," + G + "," + B + ")";
          gCtx.fillRect(px, py, cell + 0.3, cell + 0.3);
        }
      }
    }
    // 细网格线与自车标记
    gCtx.strokeStyle = "rgba(148,163,184,0.12)";
    gCtx.lineWidth = 0.7;
    for (let k = 0; k <= gs; k += 8) {
      gCtx.beginPath(); gCtx.moveTo(k * cell, 0); gCtx.lineTo(k * cell, gh); gCtx.stroke();
      gCtx.beginPath(); gCtx.moveTo(0, k * cell); gCtx.lineTo(gw, k * cell); gCtx.stroke();
    }
    // 自车位置：x=0, y=0
    const egoRow = (0 - OCC_META.grid_x_min) / OCC_META.grid_res - 0.5;
    const egoCol = (0 - OCC_META.grid_y_min) / OCC_META.grid_res - 0.5;
    const ex = (gs - 1 - egoCol) * cell + cell * 0.5;
    const ey = (gs - 1 - egoRow) * cell + cell * 0.5;
    gCtx.fillStyle = cssVar("--ppov6");
    gCtx.strokeStyle = "#0f172a";
    gCtx.lineWidth = 1.4;
    gCtx.beginPath(); gCtx.arc(ex, ey, 5.5, 0, Math.PI * 2); gCtx.fill(); gCtx.stroke();
    gCtx.beginPath(); gCtx.moveTo(ex, ey); gCtx.lineTo(ex, ey - 14); gCtx.strokeStyle = cssVar("--ppov6"); gCtx.lineWidth = 2; gCtx.stroke();

    // 2) 绘制 36 线激光极坐标扫描 + 60° 盲区演示
    const lCtx = el.cEgoLidar.getContext("2d");
    const lw = el.cEgoLidar.width, lh = el.cEgoLidar.height;
    const cx = lw * 0.5, cy = lh * 0.5, radMax = Math.min(lw, lh) * 0.44;
    lCtx.fillStyle = "#070d1a";
    lCtx.fillRect(0, 0, lw, lh);

    // 同心量程圈
    lCtx.strokeStyle = "rgba(148,163,184,0.2)";
    lCtx.lineWidth = 1;
    [0.33, 0.66, 1.0].forEach((frac) => {
      lCtx.beginPath(); lCtx.arc(cx, cy, radMax * frac, 0, Math.PI * 2); lCtx.stroke();
    });

    // 若开启 60° 盲区演示，填充盲区扇形（航向朝上）
    const occS = OCC_META.occ_start_ray;
    const occW = OCC_META.occ_width_rays;
    const nRays = OCC_META.n_rays;
    if (state.showOcc60) {
      const a0 = -Math.PI + (occS / nRays) * 2 * Math.PI;
      const a1 = -Math.PI + ((occS + occW) / nRays) * 2 * Math.PI;
      // 车体角 0 朝正上方（canvas -PI/2），+angle 为逆时针左转（canvas 减）
      lCtx.save();
      lCtx.fillStyle = "rgba(255,77,109,0.24)";
      lCtx.strokeStyle = cssVar("--shield");
      lCtx.setLineDash([4, 3]);
      lCtx.lineWidth = 1.6;
      lCtx.beginPath();
      lCtx.moveTo(cx, cy);
      lCtx.arc(cx, cy, radMax, -Math.PI * 0.5 - a1, -Math.PI * 0.5 - a0, false);
      lCtx.closePath();
      lCtx.fill();
      lCtx.stroke();
      lCtx.restore();
    }

    if (lInfo) {
      const ldBytes = decodeBase64Bytes(lInfo.frame.ld);
      for (let i = 0; i < Math.min(nRays, ldBytes.length); i++) {
        const isBlind = state.showOcc60 && i >= occS && i < occS + occW;
        const distNorm = isBlind ? 1.0 : (ldBytes[i] / 255.0);
        const bodyAng = -Math.PI + (i / nRays) * 2 * Math.PI;
        const cAng = -Math.PI * 0.5 - bodyAng;
        const tx = cx + Math.cos(cAng) * radMax * distNorm;
        const ty = cy + Math.sin(cAng) * radMax * distNorm;
        lCtx.strokeStyle = isBlind ? "rgba(255,77,109,0.35)" : "rgba(56,189,248,0.65)";
        lCtx.lineWidth = isBlind ? 1.0 : 1.5;
        lCtx.beginPath(); lCtx.moveTo(cx, cy); lCtx.lineTo(tx, ty); lCtx.stroke();
        lCtx.fillStyle = isBlind ? cssVar("--shield") : (distNorm < 0.35 ? cssVar("--ppov6") : "#38bdf8");
        lCtx.beginPath(); lCtx.arc(tx, ty, isBlind ? 2.0 : 2.8, 0, Math.PI * 2); lCtx.fill();
      }
    }
    lCtx.fillStyle = cssVar("--ppov6");
    lCtx.beginPath(); lCtx.arc(cx, cy, 4.5, 0, Math.PI * 2); lCtx.fill();
    lCtx.fillStyle = "#e2e8f0";
    lCtx.font = "700 10px -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif";
    lCtx.fillText("FRONT", cx - 16, 13);
  }

  function updateTelemetry() {
    const t = tr();
    const sc = currentScenario();
    const total = maxFrames(sc) - 1;
    const keys = activeKeys();
    el.scrubber.max = String(total);
    el.scrubber.value = String(state.frame);
    el.timeReadout.textContent = "t = " + (state.frame * META.dt).toFixed(1) + " s / " + (total * META.dt).toFixed(1) + " s";
    el.frameReadout.textContent = t.frameWord + " " + state.frame + " / " + total;

    keys.forEach((key, idx) => {
      const run = sc.runs[key];
      const card = document.getElementById("tel-card-" + idx);
      if (!run || !card) return;
      const f = frameAt(run, state.frame);
      const isPpo = (key === PPO_V5_KEY || key === PPO_V6_KEY);
      const activeSh = isPpo && isShieldedFrame(f);
      card.classList.toggle("shield-active", activeSh);
      document.getElementById("card" + idx + "-title").textContent = key;
      const badge = document.getElementById("c" + idx + "-badge");
      if (activeSh) {
        badge.textContent = t.shieldOn;
        badge.className = "badge badge-shield";
      } else {
        badge.textContent = run.collided ? t.col : (run.reached ? t.ok : t.miss);
        badge.className = "badge " + (run.collided ? "badge-danger" : (run.reached ? "badge-ok" : "badge-warn"));
      }
      document.getElementById("c" + idx + "-v").textContent = f.v.toFixed(2) + " m/s";
      document.getElementById("c" + idx + "-w").textContent = f.w.toFixed(2) + " rad/s";
      document.getElementById("c" + idx + "-clr").textContent = f.clr.toFixed(3) + " m";
      document.getElementById("c" + idx + "-min-clr").textContent = run.min_clearance_m.toFixed(3) + " m";
      document.getElementById("c" + idx + "-extra").textContent = run.sim_time_s.toFixed(1) + "s / " + run.steps;
      const auxEl = document.getElementById("c" + idx + "-aux");
      if (idx === 0 && !state.dynamicMode) {
        auxEl.textContent = run.avg_time_ms.toFixed(3) + " ms";
      } else if (isPpo) {
        const st = run.shield_stats || { intervened_calls: 0, total_calls: Math.max(1, run.steps), intervention_rate_pct: 0 };
        auxEl.textContent = st.intervention_rate_pct.toFixed(2) + "% (" + st.intervened_calls + "/" + st.total_calls + ")";
        const shNote = document.getElementById("c" + idx + "-shnote");
        if (shNote) {
          if (activeSh && f.nom) {
            shNote.textContent = (f.sh_st || "SHIELD") + " · " + t.kv.nom + ": (" + f.nom[0].toFixed(2) + "," + f.nom[1].toFixed(2) + ")→(" + f.v.toFixed(2) + "," + f.w.toFixed(2) + ")";
            shNote.style.color = cssVar("--shield");
          } else {
            shNote.textContent = f.st || "TRACKING";
            shNote.style.color = cssVar("--text-muted");
          }
        }
      } else {
        auxEl.textContent = f.st;
      }
    });
  }

  function renderTickMarks() {
    const sc = currentScenario();
    const total = Math.max(1, maxFrames(sc) - 1);
    el.tickMarks.textContent = "";
    const checkRun = sc.runs["GPU-MPPI"] || sc.runs["Smoothed + DWA"] || sc.runs["DWA"];
    if (checkRun) {
      const frames = checkRun.frames;
      const step = Math.max(1, Math.floor(frames.length / 80));
      for (let i = 0; i < frames.length; i += step) {
        if (frames[i].clr <= 0) {
          const mark = document.createElement("span");
          mark.className = "tick-dot";
          mark.style.left = ((i / total) * 100).toFixed(2) + "%";
          el.tickMarks.appendChild(mark);
        }
      }
    }
    [PPO_V5_KEY, PPO_V6_KEY].forEach((pk) => {
      const r = sc.runs[pk];
      if (!r) return;
      r.frames.forEach((f, i) => {
        if (isShieldedFrame(f)) {
          const mark = document.createElement("span");
          mark.className = "tick-shield";
          mark.style.background = pk === PPO_V5_KEY ? cssVar("--ppov5") : cssVar("--ppov6");
          mark.style.left = ((i / total) * 100).toFixed(2) + "%";
          el.tickMarks.appendChild(mark);
        }
      });
    });
  }

  function jumpToNextShield() {
    const sc = currentScenario();
    const hits = new Set();
    [PPO_V5_KEY, PPO_V6_KEY].forEach((pk) => {
      const r = sc.runs[pk];
      if (!r) return;
      r.frames.forEach((f, i) => { if (isShieldedFrame(f)) hits.add(i); });
    });
    const sorted = Array.from(hits).sort((a, b) => a - b);
    if (!sorted.length) { announce(tr().noShieldHit); return; }
    setPlaying(false);
    const nxt = sorted.find((i) => i > state.frame);
    state.frame = nxt !== undefined ? nxt : sorted[0];
    draw();
  }

  function draw() {
    const dyn = state.dynamicMode && HAS_DYNAMIC;
    const sc = currentScenario();
    if (state.split) {
      if (dyn && hasPpoRuns(sc)) {
        drawSceneOnCanvas(el.cPrimary, ["DWA", "Smoothed + DWA", "GPU-MPPI"].filter((k) => sc.runs[k]));
        drawSceneOnCanvas(el.cSecondary, [PPO_V5_KEY, PPO_V6_KEY].filter((k) => sc.runs[k]));
      } else {
        drawSceneOnCanvas(el.cPrimary, dyn ? ["Smoothed + DWA"] : ["DWA"]);
        drawSceneOnCanvas(el.cSecondary, dyn ? ["GPU-MPPI"] : ["Smoothed + DWA"]);
      }
    } else {
      drawSceneOnCanvas(el.cPrimary, activeKeys());
    }
    drawV6EgoHud();
    updateTelemetry();
  }

  function setPlaying(flag) {
    state.playing = flag;
    el.btnPlay.setAttribute("aria-pressed", String(flag));
    document.getElementById("lbl-play").textContent = flag ? tr().pause : tr().play;
    if (flag) {
      if (state.frame >= maxFrames(currentScenario()) - 1) state.frame = 0;
      state.lastTick = performance.now();
    }
  }

  function selectScenario(idx) {
    const list = activeScenarios();
    if (idx < 0 || idx >= list.length) return;
    state.scenarioIdx = idx;
    state.frame = 0;
    const sc = currentScenario();
    const desc = (state.lang === "en" && sc.description_en) ? sc.description_en : sc.description;
    el.desc.textContent = sc.name + " — " + desc;
    Array.from(el.nav.children).forEach((btn, i) => btn.setAttribute("aria-pressed", String(i === idx)));
    Array.from(el.detailBody.children).forEach((trNode, i) => trNode.classList.toggle("active-row", i === idx));
    updateStageHeaders();
    buildPlannerToggleBar();
    buildTelemetryCards();
    renderTickMarks();
    draw();
  }

  function setHeaderRow(thead, cols) {
    thead.textContent = "";
    const trNode = document.createElement("tr");
    cols.forEach((c) => {
      const th = document.createElement("th"); th.scope = "col"; th.textContent = c;
      trNode.appendChild(th);
    });
    thead.appendChild(trNode);
  }

  function appendDataRow(tbody, vals) {
    const trNode = document.createElement("tr");
    vals.forEach((v) => {
      const td = document.createElement("td"); td.textContent = v;
      trNode.appendChild(td);
    });
    tbody.appendChild(trNode);
    return trNode;
  }

  function renderBarChart(container, groups, maxVal, legendItems) {
    container.textContent = "";
    const chart = document.createElement("div");
    chart.className = "bar-chart";
    chart.setAttribute("role", "img");
    groups.forEach((g) => {
      const grp = document.createElement("div");
      grp.className = "bar-group";
      const pair = document.createElement("div");
      pair.className = "bar-pair";
      g.bars.forEach((b) => {
        const col = document.createElement("div");
        col.className = "bar-col";
        const val = document.createElement("span");
        val.className = "bar-val";
        val.textContent = b.label || b.val.toFixed(1);
        const fill = document.createElement("div");
        fill.className = "bar-fill";
        const pct = Math.max(2, Math.min(100, (b.val / maxVal) * 100));
        fill.style.height = pct.toFixed(1) + "%";
        fill.style.background = b.color;
        fill.setAttribute("title", g.name + ": " + b.val.toFixed(2) + "%");
        col.appendChild(val);
        col.appendChild(fill);
        pair.appendChild(col);
      });
      const lbl = document.createElement("div");
      lbl.className = "bar-label";
      lbl.textContent = g.name;
      if (g.sub) {
        const sub = document.createElement("span");
        sub.className = "bar-sub";
        sub.textContent = g.sub;
        lbl.appendChild(sub);
      }
      grp.appendChild(pair);
      grp.appendChild(lbl);
      chart.appendChild(grp);
    });
    container.appendChild(chart);
    if (legendItems && legendItems.length) {
      const leg = document.createElement("div");
      leg.className = "chart-legend";
      legendItems.forEach(([txt, color]) => {
        const sp = document.createElement("span");
        const sw = document.createElement("i");
        sw.style.background = color;
        sp.appendChild(sw);
        sp.appendChild(document.createTextNode(txt));
        leg.appendChild(sp);
      });
      container.appendChild(leg);
    }
  }

  function buildTablesAndNav() {
    const t = tr();
    const list = activeScenarios();
    const dyn = state.dynamicMode && HAS_DYNAMIC;
    el.nav.textContent = "";
    list.forEach((sc, idx) => {
      const btn = document.createElement("button");
      btn.type = "button"; btn.className = "chip";
      btn.textContent = (idx + 1) + ". " + sc.name;
      btn.setAttribute("aria-pressed", String(idx === state.scenarioIdx));
      btn.addEventListener("click", () => selectScenario(idx));
      el.nav.appendChild(btn);
    });

    el.summaryBody.textContent = "";
    el.detailBody.textContent = "";
    if (dyn) {
      const sc0 = list[0];
      const ppoMode = hasPpoRuns(sc0);
      if (ppoMode) {
        setHeaderRow(el.summaryHead, t.sumHeadersDyn);
        const mergedClean = [];
        const seen = new Set();
        const addSum = (s) => {
          if (!s || seen.has(s.planner)) return;
          seen.add(s.planner);
          mergedClean.push(s);
        };
        if (V5 && V5.test_a_clean_8_scenarios && V5.test_a_clean_8_scenarios.summaries) {
          V5.test_a_clean_8_scenarios.summaries.forEach(addSum);
        }
        if (V6 && V6.test_a_clean_8_scenarios && V6.test_a_clean_8_scenarios.summaries) {
          V6.test_a_clean_8_scenarios.summaries.forEach(addSum);
        }
        mergedClean.forEach((s) => {
          const tSafe = s.mean_arrival_time_safe_s != null ? s.mean_arrival_time_safe_s.toFixed(2) : "—";
          appendDataRow(el.summaryBody, [
            s.planner,
            s.success_rate_pct.toFixed(1) + "% (" + s.safe_reached + "/" + s.scenarios + ")",
            s.arrival_rate_pct.toFixed(1) + "% (" + s.reached + "/" + s.scenarios + ")",
            s.collision_rate_pct.toFixed(1) + "% (" + s.collisions + "/" + s.scenarios + ")",
            s.mean_arrival_time_all_s.toFixed(2) + " / " + tSafe + " s",
            s.smoothness_rad_s2.toFixed(3),
            s.min_clearance_worst_m.toFixed(3) + " / " + s.min_clearance_mean_m.toFixed(3) + " m",
            (s.intervention_rate_pct != null ? s.intervention_rate_pct.toFixed(2) + "%" : "0.00%"),
            s.avg_time_ms.toFixed(3) + " / " + s.p95_time_ms.toFixed(3) + " ms",
          ]);
        });
        setHeaderRow(el.detailHead, t.detHeadersDyn);
        list.forEach((sc, idx) => {
          const fmt = (r) => r ? ((r.reached ? t.yes : t.no) + "/" + (r.collided ? t.hit : t.zeroHit)) : "—";
          const r5 = sc.runs[PPO_V5_KEY], r6 = sc.runs[PPO_V6_KEY];
          const s5 = (r5 && r5.shield_stats) ? (r5.shield_stats.intervened_calls + "/" + r5.shield_stats.total_calls) : "—";
          const s6 = (r6 && r6.shield_stats) ? (r6.shield_stats.intervened_calls + "/" + r6.shield_stats.total_calls) : "—";
          const row = appendDataRow(el.detailBody, [
            sc.name,
            fmt(sc.runs["DWA"]),
            fmt(sc.runs["Smoothed + DWA"]),
            fmt(sc.runs["GPU-MPPI"]),
            fmt(r5),
            fmt(r6),
            s5 + " | " + s6,
            r6 ? (r6.min_clearance_m.toFixed(3) + "m / " + r6.sim_time_s.toFixed(1) + "s") : "—",
          ]);
          row.tabIndex = 0; row.setAttribute("role", "button");
          row.addEventListener("click", () => selectScenario(idx));
          row.addEventListener("keydown", (ev) => { if (ev.key === "Enter" || ev.key === " ") { ev.preventDefault(); selectScenario(idx); } });
        });
      } else if (V3 && V3.report && V3.report.summaries) {
        setHeaderRow(el.summaryHead, t.sumHeadersDyn.filter((_, i) => i !== 7));
        V3.report.summaries.forEach((s) => {
          const tSafe = s.mean_arrival_time_safe_s != null ? s.mean_arrival_time_safe_s.toFixed(2) : "—";
          appendDataRow(el.summaryBody, [
            s.planner,
            s.success_rate_pct.toFixed(1) + "% (" + s.safe_reached + "/" + s.scenarios + ")",
            s.arrival_rate_pct.toFixed(1) + "% (" + s.reached + "/" + s.scenarios + ")",
            s.collision_rate_pct.toFixed(1) + "% (" + s.collisions + "/" + s.scenarios + ")",
            s.mean_arrival_time_all_s.toFixed(2) + " / " + tSafe + " s",
            s.smoothness_rad_s2.toFixed(3),
            s.min_clearance_worst_m.toFixed(3) + " / " + s.min_clearance_mean_m.toFixed(3) + " m",
            s.avg_time_ms.toFixed(3) + " / " + s.p95_time_ms.toFixed(3) + " ms",
          ]);
        });
        setHeaderRow(el.detailHead, t.detHeadersDyn3);
        list.forEach((sc, idx) => {
          const d = sc.runs["DWA"], sm = sc.runs["Smoothed + DWA"], mp = sc.runs["GPU-MPPI"];
          const fmt = (r) => (r.reached ? t.yes : t.no) + " / " + (r.collided ? t.hit : t.zeroHit);
          const row = appendDataRow(el.detailBody, [
            sc.name, fmt(d), fmt(sm), fmt(mp),
            mp.sim_time_s.toFixed(1) + " s",
            mp.min_clearance_m.toFixed(3) + " m",
            mp.avg_time_ms.toFixed(3) + " ms",
          ]);
          row.tabIndex = 0; row.setAttribute("role", "button");
          row.addEventListener("click", () => selectScenario(idx));
          row.addEventListener("keydown", (ev) => { if (ev.key === "Enter" || ev.key === " ") { ev.preventDefault(); selectScenario(idx); } });
        });
      }
    } else {
      setHeaderRow(el.summaryHead, t.sumHeadersLegacy);
      (DATA.summaries || []).forEach((s) => {
        appendDataRow(el.summaryBody, [
          s.planner,
          s.arrival_rate_pct.toFixed(1) + "% (" + s.reached + "/" + s.scenarios + ")",
          s.safe_arrival_rate_pct.toFixed(1) + "% (" + s.safe_reached + "/" + s.scenarios + ")",
          (s.avg_path_length_m || 0).toFixed(3) + " m",
          (s.path_max_curvature_mean || 0).toFixed(3) + " / " + (s.path_max_curvature_worst || 0).toFixed(3),
          s.min_clearance_worst_m.toFixed(3) + " / " + s.min_clearance_mean_m.toFixed(3) + " m",
          (s.avg_smooth_time_ms || 0).toFixed(2) + " ms",
          s.avg_time_ms.toFixed(3) + " ms",
        ]);
      });
      setHeaderRow(el.detailHead, t.detHeadersLegacy);
      list.forEach((sc, idx) => {
        const dwa = sc.runs["DWA"], sm = sc.runs["Smoothed + DWA"] || dwa;
        const row = appendDataRow(el.detailBody, [
          sc.name,
          (dwa.path_length_m || 0).toFixed(2) + "m / " + (dwa.path_max_curvature || 0).toFixed(2) + " / " + dwa.min_clearance_m.toFixed(3) + "m",
          (sm.path_length_m || 0).toFixed(2) + "m / " + (sm.path_max_curvature || 0).toFixed(2) + " / " + sm.min_clearance_m.toFixed(3) + "m",
          (dwa.reached ? t.yes : t.no) + " / " + (dwa.collided ? t.hit : t.zeroHit),
          (sm.reached ? t.yes : t.no) + " / " + (sm.collided ? t.hit : t.zeroHit),
          (sm.smooth_time_ms || 0).toFixed(2) + " ms",
          sm.smooth_status || "RAW",
        ]);
        row.tabIndex = 0; row.setAttribute("role", "button");
        row.addEventListener("click", () => selectScenario(idx));
        row.addEventListener("keydown", (ev) => { if (ev.key === "Enter" || ev.key === " ") { ev.preventDefault(); selectScenario(idx); } });
      });
    }
  }

  function buildV5V6Panel() {
    if (!V5 && !V6) { el.v5v6Panel.hidden = true; return; }
    el.v5v6Panel.hidden = false;
    const t = tr();

    // 1) 顶部硬件与权重 Banner
    el.v5v6Banner.textContent = "";
    const pills = [];
    const hw = (V6 && V6.hardware) || (V5 && V5.hardware) || {};
    if (hw.gpu_name) pills.push([hw.gpu_name, ""]);
    if (V5 && V5.weights_v5_bytes) pills.push(["PPO-v5: " + (V5.weights_v5_bytes / 1024).toFixed(1) + " KB", "amber"]);
    if (V6 && V6.weights_v6_bytes) {
      const params = (V6.training_summary && V6.training_summary.actor_params) ? (" · " + V6.training_summary.actor_params.toLocaleString() + " params") : "";
      pills.push(["PPO-v6: " + (V6.weights_v6_bytes / 1024).toFixed(1) + " KB" + params, "gold"]);
    }
    if (V6 && V6.training_summary && V6.training_summary.amp_benchmark_bf16_vs_fp32) {
      pills.push(["BF16 VRAM -" + V6.training_summary.amp_benchmark_bf16_vs_fp32.bf16_vram_saving_pct.toFixed(1) + "%", ""]);
    }
    if (V5 && V5.inference_and_parity && V5.inference_and_parity.parity) {
      pills.push(["v5 NumPy↔CUDA Δv=" + V5.inference_and_parity.parity.abs_diff_v + " Δw=" + V5.inference_and_parity.parity.abs_diff_w, "shield"]);
    }
    if (V6 && V6.inference_and_parity && V6.inference_and_parity.parity) {
      pills.push(["v6 FP32 Δmax=" + V6.inference_and_parity.parity.max_abs_diff_fp32 + " BF16=" + V6.inference_and_parity.parity.max_abs_diff_bf16, "gold"]);
    }
    pills.forEach(([txt, cls]) => {
      const sp = document.createElement("span");
      sp.className = "gpu-pill" + (cls ? " " + cls : "");
      sp.textContent = txt;
      el.v5v6Banner.appendChild(sp);
    });

    // 2) KPI 卡片
    el.v5v6Kpis.textContent = "";
    const kpiItems = [];
    const v5c = V5 && V5.test_a_clean_8_scenarios && V5.test_a_clean_8_scenarios.summaries.find((s) => s.planner === "PPO-v5 + Shield");
    const v6c = V6 && V6.test_a_clean_8_scenarios && V6.test_a_clean_8_scenarios.summaries.find((s) => s.planner === "PPO-v6 + Shield");
    const v6s = V6 && V6.test_b_sim2real_occlusion_1000 && V6.test_b_sim2real_occlusion_1000.summaries.find((s) => s.planner === "PPO-v6 + Shield");
    const v6sRaw = V6 && V6.test_b_sim2real_occlusion_1000 && V6.test_b_sim2real_occlusion_1000.summaries.find((s) => s.planner === "PPO-v6 (CNN+LiDAR)");
    const occ90 = V6 && V6.test_c_occlusion_ablation && V6.test_c_occlusion_ablation.find((x) => x.condition === "drop30_occ90");

    if (v5c) kpiItems.push([t.kpiV5Clean, v5c.success_rate_pct.toFixed(1) + "%", "minClr " + v5c.min_clearance_worst_m.toFixed(3) + "m · Shield " + v5c.intervention_rate_pct.toFixed(2) + "%", "var(--ppov5)"]);
    if (v6c) kpiItems.push([t.kpiV6Clean, v6c.success_rate_pct.toFixed(1) + "%", "smooth " + v6c.smoothness_rad_s2.toFixed(3) + " · Shield " + v6c.intervention_rate_pct.toFixed(2) + "%", "var(--ppov6)"]);
    if (v6s && v6sRaw) kpiItems.push([t.kpiV6S2R, v6s.success_rate_pct.toFixed(1) + "%", "raw " + v6sRaw.success_rate_pct.toFixed(1) + "% → coll " + v6s.collision_rate_pct.toFixed(1) + "% (Shield " + v6s.intervention_rate_pct.toFixed(2) + "%)", "var(--shield)"]);
    if (occ90) kpiItems.push([t.kpiV6Occ90, occ90.v6.success_rate_pct.toFixed(2) + "%", "vs v5 " + occ90.v5.success_rate_pct.toFixed(2) + "% (+" + (occ90.v6.success_rate_pct - occ90.v5.success_rate_pct).toFixed(2) + "%)", "var(--ok)"]);
    kpiItems.forEach(([label, val, sub, color]) => {
      const box = document.createElement("div"); box.className = "kpi-box";
      const l = document.createElement("div"); l.className = "kpi-label"; l.textContent = label;
      const v = document.createElement("div"); v.className = "kpi-val"; v.style.color = color; v.textContent = val;
      const s = document.createElement("div"); s.className = "kpi-sub"; s.textContent = sub;
      box.appendChild(l); box.appendChild(v); box.appendChild(s);
      el.v5v6Kpis.appendChild(box);
    });

    // 3) 内联 SVG 柱状图（零外部库）
    const s2rGroups = [];
    if (V6 && V6.test_b_sim2real_occlusion_1000 && V6.test_b_sim2real_occlusion_1000.summaries) {
      const bMap = {};
      V6.test_b_sim2real_occlusion_1000.summaries.forEach((s) => { bMap[s.planner] = s; });
      if (bMap["PPO-v5 (vector)"]) s2rGroups.push({ name: "v5", sub: "occ60", bars: [{ val: bMap["PPO-v5 (vector)"].success_rate_pct, color: cssVar("--ppov5") }] });
      if (bMap["PPO-v6 (CNN+LiDAR)"]) s2rGroups.push({ name: "v6", sub: "occ60", bars: [{ val: bMap["PPO-v6 (CNN+LiDAR)"].success_rate_pct, color: cssVar("--ppov6") }] });
      if (bMap["PPO-v6 + Shield"]) s2rGroups.push({ name: "v6+Sh", sub: "occ60", bars: [{ val: bMap["PPO-v6 + Shield"].success_rate_pct, color: cssVar("--ok") }] });
    }
    if (V5 && V5.test_b_sim2real_stress && V5.test_b_sim2real_stress.summaries) {
      const m5 = {};
      V5.test_b_sim2real_stress.summaries.forEach((s) => { m5[s.planner] = s; });
      if (m5["PPO-v5 (best)"]) s2rGroups.push({ name: "v5", sub: "s2r", bars: [{ val: m5["PPO-v5 (best)"].success_rate_pct, color: cssVar("--ppov5") }] });
      if (m5["PPO-v5 + Shield"]) s2rGroups.push({ name: "v5+Sh", sub: "s2r", bars: [{ val: m5["PPO-v5 + Shield"].success_rate_pct, color: cssVar("--dwa") }] });
      if (m5["PPO-v4 + Shield"]) s2rGroups.push({ name: "v4+Sh", sub: "s2r", bars: [{ val: m5["PPO-v4 + Shield"].success_rate_pct, color: cssVar("--mppi") }] });
    }
    renderBarChart(el.chartS2RWrap, s2rGroups, 100, [
      ["v5", cssVar("--ppov5")],
      ["v6", cssVar("--ppov6")],
      ["v6+Shield", cssVar("--ok")],
      ["v5+Shield", cssVar("--dwa")],
      ["v4+Shield", cssVar("--mppi")],
    ]);

    const occGroups = [];
    if (V6 && V6.test_c_occlusion_ablation) {
      const condName = { clean_lidar: t.chartClean, drop15_occ60: t.chartDrop15, drop30_occ90: t.chartDrop30 };
      V6.test_c_occlusion_ablation.forEach((item) => {
        occGroups.push({
          name: condName[item.condition] || item.condition,
          sub: "Δ+" + (item.v6.success_rate_pct - item.v5.success_rate_pct).toFixed(2) + "%",
          bars: [
            { val: item.v5.success_rate_pct, color: cssVar("--ppov5"), label: item.v5.success_rate_pct.toFixed(1) },
            { val: item.v6.success_rate_pct, color: cssVar("--ppov6"), label: item.v6.success_rate_pct.toFixed(1) },
          ],
        });
      });
    }
    renderBarChart(el.chartOccWrap, occGroups, 100, [
      ["PPO-v5 (vector)", cssVar("--ppov5")],
      ["PPO-v6 (CNN+LiDAR)", cssVar("--ppov6")],
    ]);

    // 4) 干净 8 场景全量表
    setHeaderRow(el.v5v6CleanHead, t.sumHeadersDyn);
    el.v5v6CleanBody.textContent = "";
    const cleanRows = [];
    const seenC = new Set();
    const pushC = (s) => { if (s && !seenC.has(s.planner)) { seenC.add(s.planner); cleanRows.push(s); } };
    if (V5 && V5.test_a_clean_8_scenarios) V5.test_a_clean_8_scenarios.summaries.forEach(pushC);
    if (V6 && V6.test_a_clean_8_scenarios) V6.test_a_clean_8_scenarios.summaries.forEach(pushC);
    cleanRows.forEach((s) => {
      const tSafe = s.mean_arrival_time_safe_s != null ? s.mean_arrival_time_safe_s.toFixed(2) : "—";
      appendDataRow(el.v5v6CleanBody, [
        s.planner,
        s.success_rate_pct.toFixed(1) + "% (" + s.safe_reached + "/" + s.scenarios + ")",
        s.arrival_rate_pct.toFixed(1) + "% (" + s.reached + "/" + s.scenarios + ")",
        s.collision_rate_pct.toFixed(1) + "% (" + s.collisions + "/" + s.scenarios + ")",
        s.mean_arrival_time_all_s.toFixed(2) + " / " + tSafe + " s",
        s.smoothness_rad_s2.toFixed(3),
        s.min_clearance_worst_m.toFixed(3) + " / " + s.min_clearance_mean_m.toFixed(3) + " m",
        (s.intervention_rate_pct != null ? s.intervention_rate_pct.toFixed(3) + "%" : "0.000%"),
        s.avg_time_ms.toFixed(3) + " / " + s.p95_time_ms.toFixed(3) + " ms",
      ]);
    });
    if (V5 && V5.test_a_clean_8_scenarios && V5.test_a_clean_8_scenarios.v5_3seed_mean_std) {
      const ms = V5.test_a_clean_8_scenarios.v5_3seed_mean_std;
      const sh5 = V5.test_a_clean_8_scenarios.v5_shield_stats;
      el.v5v6CleanNote.textContent = "PPO-v5 3-seed mean±std: SR " + ms.success_rate_pct.mean + "±" + ms.success_rate_pct.std + "% · Smooth " + ms.smoothness_rad_s2.mean + "±" + ms.smoothness_rad_s2.std + " rad/s²"
        + (sh5 ? (" · Shield " + sh5.intervened_calls + "/" + sh5.total_calls + " (CBF=" + sh5.cbf_triggered_calls + ", TTC=" + sh5.ttc_triggered_calls + ")") : "");
    } else {
      el.v5v6CleanNote.textContent = "";
    }

    // 5) v5 1,000 局压测表
    setHeaderRow(el.v5v6S2RHead, t.s2rHeaders);
    el.v5v6S2RBody.textContent = "";
    if (V5 && V5.test_b_sim2real_stress) {
      V5.test_b_sim2real_stress.summaries.forEach((s) => {
        appendDataRow(el.v5v6S2RBody, [
          s.planner,
          s.success_rate_pct.toFixed(1) + "% (" + s.safe_reached + "/" + s.episodes + ")",
          s.arrival_rate_pct.toFixed(1) + "%",
          s.collision_rate_pct.toFixed(1) + "%",
          s.timeout_rate_pct.toFixed(1) + "%",
          s.smoothness_rad_s2.toFixed(4),
          s.min_clearance_p5_m.toFixed(3) + " / " + s.min_clearance_mean_m.toFixed(3) + " m",
          (s.intervention_rate_pct || 0).toFixed(3) + "%",
          s.avg_time_ms.toFixed(4),
        ]);
      });
      const m3 = V5.test_b_sim2real_stress.v5_3seed_mean_std;
      el.v5v6S2RNote.textContent = m3
        ? ("PPO-v5 3-seed (1,000-ep each) mean±std: SR " + m3.success_rate_pct.mean + "±" + m3.success_rate_pct.std + "% · Coll " + m3.collision_rate_pct.mean + "±" + m3.collision_rate_pct.std + "% · Smooth " + m3.smoothness_rad_s2.mean + "±" + m3.smoothness_rad_s2.std + " rad/s²")
        : "";
    }

    // 6) v6 1,000 局遮挡压测表
    setHeaderRow(el.v6S2RHead, t.s2rHeaders);
    el.v6S2RBody.textContent = "";
    if (V6 && V6.test_b_sim2real_occlusion_1000) {
      V6.test_b_sim2real_occlusion_1000.summaries.forEach((s) => {
        appendDataRow(el.v6S2RBody, [
          s.planner,
          s.success_rate_pct.toFixed(1) + "% (" + s.safe_reached + "/" + s.episodes + ")",
          s.arrival_rate_pct.toFixed(1) + "%",
          s.collision_rate_pct.toFixed(1) + "%",
          s.timeout_rate_pct.toFixed(1) + "%",
          s.smoothness_rad_s2.toFixed(4),
          s.min_clearance_p5_m.toFixed(3) + " / " + s.min_clearance_mean_m.toFixed(3) + " m",
          (s.intervention_rate_pct || 0).toFixed(3) + "%",
          s.avg_time_ms.toFixed(4),
        ]);
      });
      const sh6 = V6.test_b_sim2real_occlusion_1000.summaries.find((s) => s.shield_stats);
      el.v6S2RNote.textContent = (sh6 && sh6.shield_stats)
        ? ("PPO-v6 Shield: " + sh6.shield_stats.intervened_calls + "/" + sh6.shield_stats.total_calls + " (" + sh6.shield_stats.intervention_rate_pct + "%) · CBF=" + sh6.shield_stats.cbf_triggered_calls + " · TTC=" + sh6.shield_stats.ttc_triggered_calls + " · EmergBrake=" + sh6.shield_stats.emergency_brake_calls)
        : "";
    }

    // 7) 300 局抗遮挡消融表
    setHeaderRow(el.v6OccHead, t.occHeaders);
    el.v6OccBody.textContent = "";
    if (V6 && V6.test_c_occlusion_ablation) {
      V6.test_c_occlusion_ablation.forEach((item) => {
        const dSr = item.v6.success_rate_pct - item.v5.success_rate_pct;
        const deg = item.occ_rays * 10;
        appendDataRow(el.v6OccBody, [
          item.condition,
          Math.round(item.dropout * 100) + "% / " + Math.round(item.occ_prob * 100) + "% (" + deg + "°)",
          item.v5.success_rate_pct.toFixed(2) + "%",
          item.v6.success_rate_pct.toFixed(2) + "%",
          (dSr >= 0 ? "+" : "") + dSr.toFixed(2) + "%",
          item.v5.collision_rate_pct.toFixed(2) + "%",
          item.v6.collision_rate_pct.toFixed(2) + "%",
          item.v5.smoothness_rad_s2.toFixed(4) + " → " + item.v6.smoothness_rad_s2.toFixed(4),
          item.v5.min_clearance_mean_m.toFixed(4) + " → " + item.v6.min_clearance_mean_m.toFixed(4),
        ]);
      });
    }

    // 8) FP32 vs BF16 推理吞吐表
    setHeaderRow(el.v6LatHead, t.latHeaders);
    el.v6LatBody.textContent = "";
    if (V6 && V6.inference_and_parity) {
      const ip = V6.inference_and_parity;
      const v5ip = (V5 && V5.inference_and_parity) || null;
      const noteParts = [
        "CPU NumPy v6 e2e=" + ip.cpu_numpy_v6_e2e_ms + "ms (P95 " + ip.cpu_numpy_v6_e2e_p95_ms + "ms)",
        "net=" + ip.cpu_numpy_v6_net_only_ms + "ms",
        "v6+Shield=" + ip.cpu_numpy_v6_plus_shield_ms + "ms",
      ];
      if (v5ip) {
        noteParts.push("v5 e2e=" + v5ip.cpu_numpy_ppo_v5.e2e_mean_ms + "ms");
        noteParts.push("Shield=" + v5ip.cpu_numpy_safety_shield_only.mean_ms + "ms");
        noteParts.push("v5+Shield=" + v5ip.cpu_numpy_ppo_v5_plus_shield.e2e_mean_ms + "ms");
      }
      el.v6LatNote.textContent = noteParts.join(" · ");
      (ip.gpu_inference_fp32_vs_bf16 || []).forEach((r) => {
        appendDataRow(el.v6LatBody, [
          String(r.batch_size),
          r.fp32_mean_ms.toFixed(5),
          Math.round(r.fp32_inf_per_s).toLocaleString(),
          r.bf16_mean_ms.toFixed(5),
          Math.round(r.bf16_inf_per_s).toLocaleString(),
        ]);
      });
    }
  }

  function buildGpuPanel() {
    if (!V3 || !V3.report) { el.gpuPanel.hidden = true; return; }
    el.gpuPanel.hidden = false;
    const t = tr();
    const rep = V3.report;
    const hw = rep.hardware || {};
    el.gpuBanner.textContent = "";
    const pills = [
      hw.gpu_name ? (hw.gpu_name + " (GPU 1)") : "CPU-only",
      "PyTorch " + (hw.torch || "—"),
      "CUDA " + (hw.cuda_version || "—"),
      "VRAM " + (hw.gpu_total_vram_mib ? (hw.gpu_total_vram_mib / 1024).toFixed(1) + " GiB" : "—"),
    ];
    if (rep.parity) {
      pills.push("NumPy↔CUDA Δv=" + rep.parity.abs_diff_v + " Δw=" + rep.parity.abs_diff_w);
    }
    pills.forEach((txt) => {
      const sp = document.createElement("span"); sp.className = "gpu-pill"; sp.textContent = txt;
      el.gpuBanner.appendChild(sp);
    });

    setHeaderRow(el.gpuDynHead, t.sumHeadersDyn.filter((_, i) => i !== 7));
    el.gpuDynBody.textContent = "";
    (rep.summaries || []).forEach((s) => {
      const tSafe = s.mean_arrival_time_safe_s != null ? s.mean_arrival_time_safe_s.toFixed(2) : "—";
      appendDataRow(el.gpuDynBody, [
        s.planner,
        s.success_rate_pct.toFixed(1) + "% (" + s.safe_reached + "/" + s.scenarios + ")",
        s.arrival_rate_pct.toFixed(1) + "% (" + s.reached + "/" + s.scenarios + ")",
        s.collision_rate_pct.toFixed(1) + "% (" + s.collisions + "/" + s.scenarios + ")",
        s.mean_arrival_time_all_s.toFixed(2) + " / " + tSafe + " s",
        s.smoothness_rad_s2.toFixed(3),
        s.min_clearance_worst_m.toFixed(3) + " / " + s.min_clearance_mean_m.toFixed(3) + " m",
        s.avg_time_ms.toFixed(3) + " / " + s.p95_time_ms.toFixed(3) + " ms",
      ]);
    });

    const sc = rep.scaling || {};
    const cpuByK = {};
    (sc.single_env_cpu_numpy || []).forEach((r) => { cpuByK[r.rollouts] = r; });
    setHeaderRow(el.gpuScaleHead, t.scaleHeaders);
    el.gpuScaleBody.textContent = "";
    (sc.single_env_gpu || []).forEach((r) => {
      const cpu = cpuByK[r.rollouts];
      const sp = cpu ? (cpu.mean_ms / Math.max(r.mean_ms, 1e-6)).toFixed(1) + "×" : "—";
      appendDataRow(el.gpuScaleBody, [
        String(r.rollouts),
        r.mean_ms.toFixed(3),
        r.p95_ms.toFixed(3),
        r.steps_per_s.toFixed(1),
        Math.round(r.traj_steps_per_s).toLocaleString(),
        (r.eager_mean_ms != null ? r.eager_mean_ms : r.mean_ms).toFixed(2),
        cpu ? cpu.mean_ms.toFixed(2) : "—",
        sp,
      ]);
    });

    setHeaderRow(el.gpuBatchHead, t.batchHeaders);
    el.gpuBatchBody.textContent = "";
    (sc.batched_env_gpu || []).forEach((r) => {
      appendDataRow(el.gpuBatchBody, [
        String(r.batch_envs),
        String(r.rollouts),
        r.mean_ms.toFixed(3),
        r.p95_ms.toFixed(3),
        r.steps_per_s.toLocaleString(),
        Math.round(r.traj_steps_per_s).toLocaleString(),
        (r.eager_mean_ms != null ? r.eager_mean_ms : r.mean_ms).toFixed(2),
        r.peak_vram_mib.toFixed(2),
      ]);
    });
  }

  function toggleSplit() {
    state.split = !state.split;
    el.grid.classList.toggle("split", state.split);
    el.boxSecondary.hidden = !state.split;
    el.btnMode.setAttribute("aria-pressed", String(state.split));
    document.getElementById("lbl-mode").textContent = state.split ? tr().splitOff : tr().splitOn;
    updateStageHeaders();
    draw();
  }

  function toggleDynamicSuite() {
    if (!HAS_DYNAMIC) return;
    setPlaying(false);
    state.dynamicMode = !state.dynamicMode;
    state.scenarioIdx = 0;
    state.frame = 0;
    applyTexts();
    selectScenario(0);
    announce(state.dynamicMode ? (hasPpoRuns(currentScenario()) ? tr().suiteDyn : tr().suiteDyn3) : tr().suiteLegacy);
  }

  function openHelp() {
    state.lastFocusBeforeModal = document.activeElement;
    el.modal.classList.add("open");
    el.btnCloseHelp.focus();
  }
  function closeHelp() {
    el.modal.classList.remove("open");
    if (state.lastFocusBeforeModal && typeof state.lastFocusBeforeModal.focus === "function") {
      state.lastFocusBeforeModal.focus();
    }
  }
  function stepFrame(delta) {
    setPlaying(false);
    const total = maxFrames(currentScenario()) - 1;
    state.frame = Math.max(0, Math.min(total, state.frame + delta));
    draw();
  }

  el.btnLang.addEventListener("click", () => {
    state.lang = state.lang === "zh" ? "en" : "zh";
    try { localStorage.setItem("dwa_viewer_lang", state.lang); } catch (_err) {}
    applyTexts();
    selectScenario(state.scenarioIdx);
  });
  el.btnPlay.addEventListener("click", () => setPlaying(!state.playing));
  el.btnPrev.addEventListener("click", () => stepFrame(-1));
  el.btnNext.addEventListener("click", () => stepFrame(1));
  el.btnNextShield.addEventListener("click", jumpToNextShield);
  el.btnReset.addEventListener("click", () => { setPlaying(false); state.frame = 0; draw(); });
  el.btnMode.addEventListener("click", toggleSplit);
  el.btnTheme.addEventListener("click", () => { state.theme = state.theme === "dark" ? "light" : "dark"; applyTheme(); });
  el.btnHelp.addEventListener("click", openHelp);
  el.btnCloseHelp.addEventListener("click", closeHelp);
  el.modal.addEventListener("click", (ev) => { if (ev.target === el.modal) closeHelp(); });
  el.selSpeed.addEventListener("change", () => { state.speed = parseFloat(el.selSpeed.value) || 1; });
  el.scrubber.addEventListener("input", () => { setPlaying(false); state.frame = parseInt(el.scrubber.value, 10) || 0; draw(); });
  el.tglDynMode.addEventListener("click", toggleDynamicSuite);

  function bindToggle(btn, key) {
    btn.addEventListener("click", () => {
      state[key] = !state[key];
      btn.setAttribute("aria-pressed", String(state[key]));
      draw();
    });
  }
  bindToggle(el.tglTrails, "showTrails");
  bindToggle(el.tglMargin, "showMargin");
  bindToggle(el.tglArc, "showArc");
  bindToggle(el.tglMppiFan, "showMppiFan");
  bindToggle(el.tglSmoothPath, "showSmoothPath");
  bindToggle(el.tglInflation, "showInflation");
  bindToggle(el.tglV6Ego, "showV6Ego");
  bindToggle(el.tglOcc60, "showOcc60");

  document.addEventListener("keydown", (ev) => {
    const tag = (ev.target && ev.target.tagName) || "";
    if (tag === "INPUT" || tag === "SELECT" || tag === "TEXTAREA") return;
    if (ev.key === "Escape") { if (el.modal.classList.contains("open")) { ev.preventDefault(); closeHelp(); } return; }
    if (ev.key === " ") { ev.preventDefault(); setPlaying(!state.playing); }
    else if (ev.key === "ArrowLeft") { ev.preventDefault(); stepFrame(ev.shiftKey ? -10 : -1); }
    else if (ev.key === "ArrowRight") { ev.preventDefault(); stepFrame(ev.shiftKey ? 10 : 1); }
    else if (ev.key === "r" || ev.key === "R") { state.frame = 0; setPlaying(false); draw(); }
    else if (ev.key === "n" || ev.key === "N") { jumpToNextShield(); }
    else if (ev.key === "g" || ev.key === "G") { toggleDynamicSuite(); }
    else if (ev.key === "m" || ev.key === "M") { toggleSplit(); }
    else if (ev.key === "t" || ev.key === "T") { el.tglTrails.click(); }
    else if (ev.key === "a" || ev.key === "A") { el.tglMargin.click(); }
    else if (ev.key === "l" || ev.key === "L") { el.tglArc.click(); }
    else if (ev.key === "f" || ev.key === "F") { el.tglMppiFan.click(); }
    else if (ev.key === "s" || ev.key === "S") { el.tglSmoothPath.click(); }
    else if (ev.key === "i" || ev.key === "I") { el.tglInflation.click(); }
    else if (ev.key === "v" || ev.key === "V") { el.tglV6Ego.click(); }
    else if (ev.key === "o" || ev.key === "O") { el.tglOcc60.click(); }
    else if (ev.key === "d" || ev.key === "D") { el.btnTheme.click(); }
    else if (ev.key === "e" || ev.key === "E") { el.btnLang.click(); }
    else if (ev.key === "?" || ev.key === "h" || ev.key === "H") {
      if (el.modal.classList.contains("open")) closeHelp(); else openHelp();
    } else if (/^[1-9]$/.test(ev.key)) {
      const idx = parseInt(ev.key, 10) - 1;
      if (idx < activeScenarios().length) selectScenario(idx);
    }
  });

  function hasActiveShieldFrame() {
    const sc = currentScenario();
    if (!sc || !sc.runs) return false;
    return [PPO_V5_KEY, PPO_V6_KEY].some((pk) => sc.runs[pk] && isShieldedFrame(frameAt(sc.runs[pk], state.frame)));
  }

  function loop(now) {
    if (state.playing) {
      const dtSec = Math.min(0.1, (now - state.lastTick) / 1000);
      state.lastTick = now;
      state.accum += dtSec * state.speed;
      if (state.accum >= META.dt) {
        const steps = Math.floor(state.accum / META.dt);
        state.accum -= steps * META.dt;
        const total = maxFrames(currentScenario()) - 1;
        state.frame = Math.min(total, state.frame + steps);
        state.pulsePhase += 0.35 * steps;
        draw();
        if (state.frame >= total) setPlaying(false);
      }
    } else if (!REDUCED_MOTION && hasActiveShieldFrame()) {
      state.pulsePhase = (now / 190) % (Math.PI * 2);
      draw();
    }
    requestAnimationFrame(loop);
  }

  applyTexts();
  applyTheme();
  selectScenario(0);
  if (typeof ResizeObserver !== "undefined") {
    new ResizeObserver(() => draw()).observe(el.grid);
  } else {
    window.addEventListener("resize", draw);
  }
  if (!REDUCED_MOTION) state.lastTick = performance.now();
  requestAnimationFrame(loop);
})();
</script>
</body>
</html>
"""

PPO_V5_LABEL = "PPO-v5 + Shield"
PPO_V6_LABEL = "PPO-v6 (CNN+LiDAR) + Shield"


def _encode_sparse_grid_b64(grid: np.ndarray) -> str:
    """将 `[2, 32, 32]` 浮点占据栅格量化为 4bit 并做稀疏 `(flat_idx<<4 | q)` 小端 uint16 base64 编码。"""
    q = np.rint(np.clip(np.asarray(grid, dtype=np.float32), 0.0, 1.0) * 15.0).astype(np.uint16).reshape(-1)
    nz_idx = np.nonzero(q)[0].astype(np.uint16)
    packed = (nz_idx << np.uint16(4)) | q[nz_idx]
    return base64.b64encode(packed.astype("<u2").tobytes()).decode("ascii")


def _encode_lidar_b64(lidar_norm: np.ndarray) -> str:
    """将归一化 36 线激光距离量化为 uint8 base64 字符串。"""
    q = np.rint(np.clip(np.asarray(lidar_norm, dtype=np.float32), 0.0, 1.0) * 255.0).astype(np.uint8)
    return base64.b64encode(q.tobytes()).decode("ascii")


def _trim_report_histories(report: dict[str, Any] | None) -> dict[str, Any] | None:
    """剔除训练过程逐 update 的冗长 history 列表，保留全部实测汇总/配置/消融/一致性数值。"""
    if report is None:
        return None
    cloned = json.loads(json.dumps(report))
    t3 = cloned.get("training_3seed_summary")
    if isinstance(t3, dict) and isinstance(t3.get("seeds"), list):
        for s in t3["seeds"]:
            if isinstance(s, dict):
                s.pop("history", None)
    ts = cloned.get("training_summary")
    if isinstance(ts, dict):
        ts.pop("history", None)
    return cloned


def compact_v3_traces(
    v3_traces: dict[str, Any],
    *,
    fan_stride: int = 2,
    max_fan_rollouts: int = 8,
    dedup_dyn_obs: bool = True,
) -> dict[str, Any]:
    """在不丢失任何轨迹帧精度的前提下压缩 MPPI 采样束与重复障碍数组以控制 HTML 体积。"""
    from benchmark_mppi_v3 import DT, _pack_frame_obs
    from dynamic_obstacles import build_dynamic_scenarios

    sc_map = {sc.name: sc for sc in build_dynamic_scenarios()}
    out_scenarios: list[dict[str, Any]] = []

    for sc_data in v3_traces.get("scenarios", []):
        sc_copy = json.loads(json.dumps(sc_data))
        runs = sc_copy.get("runs", {})
        max_len = max((len(rv.get("frames", [])) for rv in runs.values()), default=0)

        # 生成统一的逐帧动态障碍物序列（含瞬时速度箭头），消除 5 份 run 的重复存储
        if dedup_dyn_obs and sc_copy.get("name") in sc_map and max_len > 0:
            sc_obj = sc_map[sc_copy["name"]]
            wall_set = set(sc_obj.wall_boxes)
            sc_copy["dyn_obs"] = [
                _pack_frame_obs(sc_obj.planning_obstacles_at(k * DT), wall_set)
                for k in range(max_len)
            ]

        for rname, rv in runs.items():
            frames = rv.get("frames", [])
            last_idx = len(frames) - 1
            for k, f in enumerate(frames):
                if dedup_dyn_obs and "dyn_obs" in sc_copy:
                    f.pop("obs", None)
                if rname != "GPU-MPPI":
                    f.pop("fan", None)
                elif "fan" in f:
                    raw_fan = f["fan"]
                    if not raw_fan or (fan_stride > 1 and (k % fan_stride != 0) and k != last_idx):
                        f.pop("fan", None)
                    else:
                        safe_items = sorted([x for x in raw_fan if x.get("safe")], key=lambda x: -float(x.get("w", 0.0)))
                        bad_items = [x for x in raw_fan if not x.get("safe")]
                        keep = safe_items[: max(1, max_fan_rollouts - min(2, len(bad_items)))] + bad_items[:2]
                        f["fan"] = [
                            {
                                "w": round(float(item.get("w", 0.0)), 2),
                                "safe": bool(item.get("safe", True)),
                                "pts": [[round(float(p[0]), 2), round(float(p[1]), 2)] for p in item.get("pts", [])],
                            }
                            for item in keep
                        ]
                if "arc" in f and not f["arc"]:
                    f.pop("arc", None)
        out_scenarios.append(sc_copy)

    return {"scenarios": out_scenarios}


def export_ppo_v5_v6_traces(
    *,
    v5_weights: str | pathlib.Path | None = None,
    v6_weights: str | pathlib.Path | None = None,
    grid_stride: int = 3,
    lidar_stride: int = 2,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """纯 NumPy 在 8 个动态行人基准场景上导出 PPO-v5+Shield 与 PPO-v6+Shield 真实闭环轨迹。"""
    from benchmark_mppi_v3 import (
        DEFAULT_SMOOTHER_CFG,
        DT,
        GOAL_TOL,
        _build_costmap_cache,
        _compute_min_clearance,
        _step_diff_drive,
    )
    from dynamic_obstacles import build_dynamic_scenarios
    from multimodal_nav_policy import (
        DEFAULT_WEIGHTS_V6_PATH,
        GRID_RES,
        GRID_SIZE,
        GRID_X_MIN,
        GRID_Y_MIN,
        MultimodalNavPolicy,
    )
    from path_smoother import PathSmoother, compute_path_metrics
    from rl_ppo_policy import MAX_LIDAR_RANGE, N_RAYS, RLPPOPolicy, ROBOT_RADIUS
    from safety_shield import SafetyShield, SafetyShieldConfig, ShieldedPolicy

    w5_path = pathlib.Path(v5_weights) if v5_weights else (SRC_DIR / "rl_ppo_weights_v5.npz")
    w6_path = pathlib.Path(v6_weights) if v6_weights else DEFAULT_WEIGHTS_V6_PATH

    pol_v5 = RLPPOPolicy(w5_path)
    pol_v6 = MultimodalNavPolicy(w6_path)
    shield_cfg = SafetyShieldConfig()

    scenarios = build_dynamic_scenarios()
    costmaps = _build_costmap_cache(scenarios)
    smoother = PathSmoother(DEFAULT_SMOOTHER_CFG)

    def _run_one(label: str, pol: Any, sc: Any, ref_path: list[tuple[float, float]], is_v6: bool) -> dict[str, Any]:
        shield = SafetyShield(shield_cfg)
        wrapped = ShieldedPolicy(pol, shield)
        wrapped.reset()
        p_metrics = compute_path_metrics(
            ref_path,
            costmap=costmaps[sc.costmap_id],
            obstacles=list(sc.static_obstacles),
            robot_radius=ROBOT_RADIUS,
        )
        pose = sc.start
        vel = (0.0, 0.0)
        gx, gy = ref_path[-1]
        min_clr = math.inf
        collided = False
        reached = False
        step_times_ms: list[float] = []
        w_jerk_sum = 0.0
        traj_len = 0.0
        steps = 0
        frames: list[dict[str, Any]] = []

        for step in range(sc.max_steps):
            sim_t = step * DT
            obs_snap = sc.obstacles_at(sim_t)
            obs_input = sc.planning_obstacles_at(sim_t)
            clr = _compute_min_clearance(pose[0], pose[1], obs_snap)
            if clr < min_clr:
                min_clr = clr
            if clr <= 0.0:
                collided = True

            if math.hypot(gx - pose[0], gy - pose[1]) <= GOAL_TOL:
                reached = True
                frames.append({
                    "t": round(sim_t, 2),
                    "p": [round(pose[0], 3), round(pose[1], 3), round(pose[2], 3)],
                    "v": round(vel[0], 3),
                    "w": round(vel[1], 3),
                    "clr": round(clr, 3),
                    "st": "GOAL_REACHED",
                    "shield_intervened": False,
                })
                break

            t0 = time.perf_counter()
            cmd = wrapped.compute_cmd(pose, vel, ref_path, obs_input)
            step_times_ms.append((time.perf_counter() - t0) * 1000.0)

            intervened = bool(wrapped.last_intervened)
            raw_arc = getattr(wrapped, "last_trajectory", None) or []
            arc = [[round(pt[0], 2), round(pt[1], 2)] for pt in raw_arc[::3]]
            if raw_arc:
                last_pt = [round(raw_arc[-1][0], 2), round(raw_arc[-1][1], 2)]
                if not arc or arc[-1] != last_pt:
                    arc.append(last_pt)

            f_item: dict[str, Any] = {
                "t": round(sim_t, 2),
                "p": [round(pose[0], 3), round(pose[1], 3), round(pose[2], 3)],
                "v": round(vel[0], 3),
                "w": round(vel[1], 3),
                "clr": round(clr, 3),
                "st": str(wrapped.last_status),
                "shield_intervened": intervened,
            }
            if arc:
                f_item["arc"] = arc
            if intervened:
                nom = shield.last_nominal_cmd
                f_item["sh_st"] = shield.last_status
                f_item["nom"] = [round(float(nom[0]), 3), round(float(nom[1]), 3)]

            if is_v6 and pol.last_grid is not None:
                if step == 0 or intervened or (step % max(1, grid_stride) == 0):
                    f_item["g"] = _encode_sparse_grid_b64(pol.last_grid)
                if pol.last_vec is not None and (step == 0 or intervened or (step % max(1, lidar_stride) == 0)):
                    f_item["ld"] = _encode_lidar_b64(pol.last_vec[:N_RAYS])

            frames.append(f_item)

            prev_pose = pose
            prev_w = vel[1]
            pose, vel = _step_diff_drive(pose, vel, cmd, DT)
            traj_len += math.hypot(pose[0] - prev_pose[0], pose[1] - prev_pose[1])
            w_jerk_sum += abs(vel[1] - prev_w) / DT
            steps += 1

        final_clr = _compute_min_clearance(pose[0], pose[1], sc.obstacles_at(steps * DT))
        min_clr = min(min_clr, final_clr)
        if final_clr <= 0.0:
            collided = True
        if not reached and math.hypot(gx - pose[0], gy - pose[1]) <= GOAL_TOL:
            reached = True

        if not frames or frames[-1]["t"] < round(steps * DT, 2):
            frames.append({
                "t": round(steps * DT, 2),
                "p": [round(pose[0], 3), round(pose[1], 3), round(pose[2], 3)],
                "v": round(vel[0], 3),
                "w": round(vel[1], 3),
                "clr": round(final_clr, 3),
                "st": "GOAL_REACHED" if reached else str(wrapped.last_status),
                "shield_intervened": False,
            })

        return {
            "planner": label,
            "reached": reached,
            "collided": collided,
            "safe_reached": (reached and not collided),
            "sim_time_s": round(steps * DT, 2),
            "steps": steps,
            "min_clearance_m": round(min_clr, 3),
            "avg_time_ms": round(float(np.mean(step_times_ms)) if step_times_ms else 0.0, 3),
            "p95_time_ms": round(float(np.percentile(step_times_ms, 95)) if step_times_ms else 0.0, 3),
            "smoothness_rad_s2": round(w_jerk_sum / max(1, steps), 3),
            "traj_length_m": round(traj_len, 3),
            "path_length_m": round(p_metrics.length_m, 3),
            "shield_stats": shield.get_stats(),
            "frames": frames,
        }

    by_scenario: dict[str, dict[str, Any]] = {}
    for sc in scenarios:
        sm = smoother.smooth(sc.path, costmap=costmaps[sc.costmap_id], obstacles=list(sc.static_obstacles))
        by_scenario[sc.name] = {
            PPO_V5_LABEL: _run_one(PPO_V5_LABEL, pol_v5, sc, sm.path, is_v6=False),
            PPO_V6_LABEL: _run_one(PPO_V6_LABEL, pol_v6, sc, sm.path, is_v6=True),
        }

    ego_meta = {
        "grid_size": GRID_SIZE,
        "grid_res": GRID_RES,
        "grid_x_min": GRID_X_MIN,
        "grid_y_min": GRID_Y_MIN,
        "n_rays": N_RAYS,
        "max_lidar_range": MAX_LIDAR_RANGE,
        "occ_start_ray": 15,
        "occ_width_rays": 6,
        "occ_deg": 60,
    }
    return by_scenario, ego_meta


def extract_payload_from_html(html_path: str | pathlib.Path) -> dict[str, Any]:
    """从已有离线回放 HTML 提取内嵌 JSON 数据包（用于无 GPU 复用经典/v3 实测轨迹）。"""
    html = pathlib.Path(html_path).read_text(encoding="utf-8")
    marker = 'id="bench-data" type="application/json">'
    i1 = html.index(marker) + len(marker)
    i2 = html.index("</script>", i1)
    return json.loads(html[i1:i2])


def export_html_viewer(
    payload: dict[str, Any],
    output_path: str | pathlib.Path,
    *,
    v3_report: dict[str, Any] | None = None,
    v3_traces: dict[str, Any] | None = None,
    v5_report: dict[str, Any] | None = None,
    v6_report: dict[str, Any] | None = None,
    ego_meta: dict[str, Any] | None = None,
) -> pathlib.Path:
    """将经典基准、v3 动态/GPU-MPPI 与可选 v5/v6 实测数据注入零外链模板，导出离线单文件 HTML。"""
    merged = dict(payload)
    if v3_report is not None or v3_traces is not None or ego_meta is not None:
        v3_obj = dict(merged.get("v3") or {})
        if v3_report is not None:
            v3_obj["report"] = v3_report
        if v3_traces is not None:
            v3_obj["scenarios"] = v3_traces.get("scenarios", [])
        if ego_meta is not None:
            v3_obj["ego_meta"] = ego_meta
        merged["v3"] = v3_obj
    if v5_report is not None:
        merged["v5"] = _trim_report_histories(v5_report)
    if v6_report is not None:
        merged["v6"] = _trim_report_histories(v6_report)
    safe_json = json.dumps(merged, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    html = _HTML_TEMPLATE.replace("__BENCH_PAYLOAD__", safe_json)
    out = pathlib.Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    return out


def build_upgraded_viewer(
    *,
    base_html: str | pathlib.Path,
    out_html: str | pathlib.Path,
    v5_json: str | pathlib.Path,
    v6_json: str | pathlib.Path,
    v5_weights: str | pathlib.Path | None = None,
    v6_weights: str | pathlib.Path | None = None,
    fan_stride: int = 2,
    max_fan_rollouts: int = 8,
    grid_stride: int = 3,
    lidar_stride: int = 2,
) -> dict[str, Any]:
    """在本地纯 NumPy 环境下合成包含 v1–v6 全部回放轨迹与实测看板的离线 HTML。"""
    base_payload = extract_payload_from_html(base_html)
    v3_old = base_payload.get("v3") or {}
    v3_report = v3_old.get("report")
    v3_compact = compact_v3_traces(
        {"scenarios": v3_old.get("scenarios", [])},
        fan_stride=fan_stride,
        max_fan_rollouts=max_fan_rollouts,
        dedup_dyn_obs=True,
    )

    ppo_runs_by_sc, ego_meta = export_ppo_v5_v6_traces(
        v5_weights=v5_weights,
        v6_weights=v6_weights,
        grid_stride=grid_stride,
        lidar_stride=lidar_stride,
    )

    for sc in v3_compact["scenarios"]:
        extra = ppo_runs_by_sc.get(sc["name"], {})
        for label, trace in extra.items():
            sc["runs"][label] = trace

    v5_report = json.loads(pathlib.Path(v5_json).read_text(encoding="utf-8"))
    v6_report = json.loads(pathlib.Path(v6_json).read_text(encoding="utf-8"))

    out_path = export_html_viewer(
        base_payload,
        out_html,
        v3_report=v3_report,
        v3_traces=v3_compact,
        v5_report=v5_report,
        v6_report=v6_report,
        ego_meta=ego_meta,
    )
    size_bytes = out_path.stat().st_size

    v5_tot = sum(r[PPO_V5_LABEL]["shield_stats"]["total_calls"] for r in ppo_runs_by_sc.values())
    v5_int = sum(r[PPO_V5_LABEL]["shield_stats"]["intervened_calls"] for r in ppo_runs_by_sc.values())
    v6_tot = sum(r[PPO_V6_LABEL]["shield_stats"]["total_calls"] for r in ppo_runs_by_sc.values())
    v6_int = sum(r[PPO_V6_LABEL]["shield_stats"]["intervened_calls"] for r in ppo_runs_by_sc.values())
    return {
        "out_html": str(out_path),
        "size_bytes": size_bytes,
        "size_mb": round(size_bytes / (1024.0 * 1024.0), 3),
        "v5_shield_rate_pct": round(100.0 * v5_int / max(1, v5_tot), 3),
        "v5_shield_counts": (v5_int, v5_tot),
        "v6_shield_rate_pct": round(100.0 * v6_int / max(1, v6_tot), 3),
        "v6_shield_counts": (v6_int, v6_tot),
    }


def main() -> None:
    repo_root = SRC_DIR.parent
    parser = argparse.ArgumentParser(description="导出 Isaac Sweeper v6 离线交互回放页")
    parser.add_argument("--base-html", default=str(repo_root / "docs" / "dwa_benchmark_viewer.html"))
    parser.add_argument("--out-html", default=str(repo_root / "docs" / "dwa_benchmark_viewer.html"))
    parser.add_argument("--v5-json", default=str(repo_root / "docs" / "v5_sim2real_benchmark.json"))
    parser.add_argument("--v6-json", default=str(repo_root / "docs" / "v6_multimodal_benchmark.json"))
    parser.add_argument("--v5-weights", default=str(SRC_DIR / "rl_ppo_weights_v5.npz"))
    parser.add_argument("--v6-weights", default=str(SRC_DIR / "multimodal_weights_v6.npz"))
    parser.add_argument("--fan-stride", type=int, default=2)
    parser.add_argument("--max-fan-rollouts", type=int, default=8)
    parser.add_argument("--grid-stride", type=int, default=3)
    parser.add_argument("--lidar-stride", type=int, default=2)
    args = parser.parse_args()

    stats = build_upgraded_viewer(
        base_html=args.base_html,
        out_html=args.out_html,
        v5_json=args.v5_json,
        v6_json=args.v6_json,
        v5_weights=args.v5_weights,
        v6_weights=args.v6_weights,
        fan_stride=args.fan_stride,
        max_fan_rollouts=args.max_fan_rollouts,
        grid_stride=args.grid_stride,
        lidar_stride=args.lidar_stride,
    )
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
