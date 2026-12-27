"""零外部依赖的 Pure Pursuit / 原始折线 DWA / 膨胀层平滑路径 DWA 离线交互回放器生成器。

设计重点（生产级交互体验）：
- 视觉细节：深浅双色高对比度主题、色盲友好配色（琥珀虚线 vs 天蓝实线 vs 青绿实线）、
  可选膨胀代价热力图叠加、原始折线与平滑参考路径对比、DPR 高清 Canvas、
  时间轴碰撞刻度标记、实时遥测 HUD 与可点击场景汇总表；
- 键盘快捷键：Space 播放/暂停、←/→ 单步（Shift 10 步）、R 重置、1-6 切换场景、
  M 叠加/并排视图、T 轨迹线、A 安全裕度圈、L DWA 预测弧、S 平滑参考路径、I 膨胀代价层、
  D 深浅主题、? 帮助、Esc 关闭；
- 移动端/窄屏响应式：适配 360px 窄屏、触控友好的 >=44px 按钮热区、横向可滚动对比表；
- 无障碍体验：语义化地标、跳至主内容链接、aria-label/aria-pressed/aria-live、
  可见焦点环、模态对话框焦点管理以及 prefers-reduced-motion 尊重。
"""

from __future__ import annotations

import json
import pathlib
from typing import Any

_HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Pure Pursuit vs 原始折线 DWA vs 膨胀层平滑路径 DWA 交互回放器</title>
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
  :focus-visible {
    outline: 3px solid var(--focus);
    outline-offset: 2px;
  }
  .wrap {
    max-width: 1280px;
    margin: 0 auto;
    padding: 16px;
  }
  header.topbar {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    margin-bottom: 14px;
  }
  .brand h1 {
    margin: 0;
    font-size: clamp(1.15rem, 2.2vw, 1.55rem);
    letter-spacing: -0.01em;
  }
  .brand p {
    margin: 2px 0 0;
    color: var(--text-muted);
    font-size: 0.88rem;
  }
  .top-actions {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
  }
  .btn, .chip, select {
    appearance: none;
    border: 1px solid var(--border);
    background: var(--surface);
    color: var(--text);
    border-radius: 10px;
    min-height: 44px;
    padding: 8px 13px;
    font: inherit;
    font-size: 0.88rem;
    font-weight: 600;
    cursor: pointer;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    gap: 6px;
    transition: border-color 0.15s ease, background 0.15s ease, transform 0.08s ease;
  }
  .btn:hover, .chip:hover, select:hover { border-color: var(--focus); background: var(--surface-2); }
  .btn[aria-pressed="true"], .chip[aria-pressed="true"] {
    background: var(--dwa);
    color: #06121f;
    border-color: var(--dwa);
  }
  [data-theme="light"] .btn[aria-pressed="true"],
  [data-theme="light"] .chip[aria-pressed="true"] {
    color: #ffffff;
  }
  .btn-primary {
    background: var(--dwa);
    color: #06121f;
    border-color: var(--dwa);
  }
  [data-theme="light"] .btn-primary { color: #ffffff; }
  .kbd {
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    font-size: 0.72rem;
    padding: 1px 6px;
    border-radius: 5px;
    border: 1px solid var(--border);
    background: var(--surface-2);
    color: var(--text-muted);
  }
  nav.scenario-nav {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin-bottom: 14px;
  }
  .card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    box-shadow: var(--shadow);
    padding: 14px;
    margin-bottom: 14px;
  }
  .canvas-grid {
    display: grid;
    grid-template-columns: 1fr;
    gap: 12px;
  }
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
    font-size: 0.85rem;
    font-weight: 600;
    gap: 8px;
    flex-wrap: wrap;
  }
  .legend {
    display: inline-flex;
    flex-wrap: wrap;
    gap: 12px;
    font-size: 0.82rem;
    color: var(--text-muted);
  }
  .dot {
    display: inline-block;
    width: 11px;
    height: 11px;
    border-radius: 50%;
    vertical-align: middle;
    margin-right: 4px;
  }
  .dot-pp { background: var(--pp); }
  .dot-dwa { background: var(--dwa); }
  .dot-smdwa { background: var(--smdwa); }
  .dot-col { background: var(--danger); }
  canvas {
    display: block;
    width: 100%;
    height: 390px;
    touch-action: manipulation;
  }
  .controls {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 8px;
    margin-top: 12px;
  }
  .timeline-wrap {
    flex: 1 1 220px;
    display: flex;
    flex-direction: column;
    gap: 4px;
    min-width: 180px;
  }
  .timeline-meta {
    display: flex;
    justify-content: space-between;
    font-size: 0.8rem;
    color: var(--text-muted);
    font-variant-numeric: tabular-nums;
  }
  .scrubber-box {
    position: relative;
    display: flex;
    align-items: center;
    min-height: 32px;
  }
  input[type="range"] {
    width: 100%;
    min-height: 32px;
    accent-color: var(--dwa);
    cursor: pointer;
    margin: 0;
  }
  .tick-marks {
    position: absolute;
    left: 6px;
    right: 6px;
    bottom: 0;
    height: 5px;
    pointer-events: none;
  }
  .tick-dot {
    position: absolute;
    width: 3px;
    height: 5px;
    border-radius: 2px;
    background: var(--danger);
    transform: translateX(-50%);
  }
  .telemetry {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 10px;
    margin-top: 12px;
  }
  .tel-card {
    background: var(--surface-2);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 10px 12px;
  }
  .tel-title {
    display: flex;
    align-items: center;
    justify-content: space-between;
    font-weight: 700;
    font-size: 0.9rem;
    margin-bottom: 6px;
  }
  .badge {
    font-size: 0.74rem;
    font-weight: 700;
    padding: 2px 8px;
    border-radius: 999px;
    border: 1px solid currentColor;
  }
  .badge-ok { color: var(--ok); }
  .badge-danger { color: var(--danger); }
  .badge-warn { color: var(--pp); }
  .kv {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 6px;
    font-size: 0.82rem;
    font-variant-numeric: tabular-nums;
  }
  .kv span { display: block; color: var(--text-muted); font-size: 0.74rem; }
  .table-scroll {
    overflow-x: auto;
    -webkit-overflow-scrolling: touch;
  }
  table {
    width: 100%;
    border-collapse: collapse;
    min-width: 660px;
    font-size: 0.86rem;
    font-variant-numeric: tabular-nums;
  }
  th, td {
    text-align: left;
    padding: 9px 10px;
    border-bottom: 1px solid var(--border);
  }
  th {
    color: var(--text-muted);
    font-weight: 700;
    background: var(--surface-2);
  }
  tbody tr { cursor: pointer; }
  tbody tr:hover { background: var(--surface-2); }
  tbody tr.active-row { background: rgba(56, 189, 248, 0.14); }
  .sr-only {
    position: absolute;
    width: 1px;
    height: 1px;
    padding: 0;
    margin: -1px;
    overflow: hidden;
    clip: rect(0, 0, 0, 0);
    white-space: nowrap;
    border: 0;
  }
  .modal-backdrop {
    position: fixed;
    inset: 0;
    background: rgba(2, 6, 23, 0.72);
    display: none;
    align-items: center;
    justify-content: center;
    padding: 16px;
    z-index: 100;
  }
  .modal-backdrop.open { display: flex; }
  .modal {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    max-width: 520px;
    width: 100%;
    padding: 18px;
    box-shadow: var(--shadow);
  }
  .modal h2 { margin: 0 0 10px; font-size: 1.1rem; }
  .shortcut-list {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 8px 14px;
    font-size: 0.86rem;
    margin-bottom: 14px;
  }
  .shortcut-list div {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 6px;
    padding: 4px 0;
    border-bottom: 1px dashed var(--border);
  }
  footer {
    text-align: center;
    color: var(--text-muted);
    font-size: 0.8rem;
    padding: 12px 0 20px;
  }
  @media (max-width: 860px) {
    .canvas-grid.split { grid-template-columns: 1fr; }
    .telemetry { grid-template-columns: 1fr; }
    canvas { height: 320px; }
  }
  @media (max-width: 520px) {
    .wrap { padding: 10px; }
    .card { padding: 10px; }
    canvas { height: 260px; }
    .kv { grid-template-columns: repeat(2, minmax(0, 1fr)); }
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
<a class="skip-link" href="#main-content">跳至主内容</a>
<div class="wrap">
  <header class="topbar">
    <div class="brand">
      <h1>DWA 局部规划与膨胀层路径平滑交互回放器</h1>
      <p id="scenario-desc">加载中...</p>
    </div>
    <div class="top-actions">
      <button type="button" class="btn" id="btn-mode" aria-pressed="false" aria-label="切换叠加或并排对比视图">并排视图 <span class="kbd">M</span></button>
      <button type="button" class="btn" id="btn-theme" aria-pressed="false" aria-label="切换深浅色主题">浅色主题 <span class="kbd">D</span></button>
      <button type="button" class="btn" id="btn-help" aria-haspopup="dialog" aria-label="打开快捷键说明">快捷键 <span class="kbd">?</span></button>
    </div>
  </header>

  <nav class="scenario-nav" id="scenario-nav" aria-label="测试场景切换"></nav>

  <main id="main-content">
    <section class="card" aria-label="轨迹可视化回放区">
      <div id="canvas-grid" class="canvas-grid">
        <div class="stage-box" id="box-primary">
          <div class="stage-head">
            <span id="stage-label-primary">叠加对比视图（PP 虚线 / 原始 DWA 天蓝 / 平滑 DWA 青绿）</span>
            <span class="legend">
              <span><i class="dot dot-pp"></i>Pure Pursuit</span>
              <span><i class="dot dot-dwa"></i>原始折线 + DWA</span>
              <span><i class="dot dot-smdwa"></i>平滑路径 + DWA</span>
              <span><i class="dot dot-col"></i>碰撞预警</span>
            </span>
          </div>
          <canvas id="canvas-primary" role="img" aria-label="三种导航方案轨迹叠加回放画布"></canvas>
        </div>
        <div class="stage-box" id="box-secondary" hidden>
          <div class="stage-head">
            <span>膨胀层平滑路径 + DWA</span>
            <span class="legend"><span><i class="dot dot-smdwa"></i>平滑参考线 + 预测圆弧 + 实走轨迹</span></span>
          </div>
          <canvas id="canvas-secondary" role="img" aria-label="膨胀层平滑路径加 DWA 独立轨迹回放画布"></canvas>
        </div>
      </div>

      <div class="controls" role="group" aria-label="回放控制">
        <button type="button" class="btn btn-primary" id="btn-play" aria-pressed="false" aria-label="播放或暂停回放">播放 <span class="kbd">Space</span></button>
        <button type="button" class="btn" id="btn-prev" aria-label="后退一帧">上一帧 <span class="kbd">←</span></button>
        <button type="button" class="btn" id="btn-next" aria-label="前进一帧">下一帧 <span class="kbd">→</span></button>
        <button type="button" class="btn" id="btn-reset" aria-label="重置到第 0 帧">重置 <span class="kbd">R</span></button>
        <select id="sel-speed" aria-label="选择回放倍速">
          <option value="0.5">0.5× 慢放</option>
          <option value="1" selected>1× 正常</option>
          <option value="2">2× 快进</option>
          <option value="4">4× 极速</option>
        </select>
        <div class="timeline-wrap">
          <div class="timeline-meta">
            <span id="time-readout">t = 0.0 s / 0.0 s</span>
            <span id="frame-readout">帧 0 / 0</span>
          </div>
          <div class="scrubber-box">
            <input type="range" id="scrubber" min="0" max="0" step="1" value="0" aria-label="拖动回放时间轴">
            <div class="tick-marks" id="tick-marks" aria-hidden="true"></div>
          </div>
        </div>
      </div>

      <div class="controls" role="group" aria-label="图层显示开关">
        <button type="button" class="chip" id="tgl-trails" aria-pressed="true">历史轨迹 <span class="kbd">T</span></button>
        <button type="button" class="chip" id="tgl-margin" aria-pressed="true">安全裕度圈 <span class="kbd">A</span></button>
        <button type="button" class="chip" id="tgl-arc" aria-pressed="true">DWA 预测弧 <span class="kbd">L</span></button>
        <button type="button" class="chip" id="tgl-smooth-path" aria-pressed="true">平滑参考路径 <span class="kbd">S</span></button>
        <button type="button" class="chip" id="tgl-inflation" aria-pressed="true">膨胀代价热力图 <span class="kbd">I</span></button>
      </div>

      <div class="telemetry">
        <div class="tel-card" id="tel-pp">
          <div class="tel-title"><span>Pure Pursuit（原始折线）</span><span class="badge" id="pp-badge">--</span></div>
          <div class="kv">
            <div><span>线速度 v</span><strong id="pp-v">0.00 m/s</strong></div>
            <div><span>角速度 w</span><strong id="pp-w">0.00 rad/s</strong></div>
            <div><span>当前净距</span><strong id="pp-clr">0.000 m</strong></div>
            <div><span>最小净距</span><strong id="pp-min-clr">0.000 m</strong></div>
            <div><span>路径长 / 曲率</span><strong id="pp-path">--</strong></div>
            <div><span>平均耗时</span><strong id="pp-ms">0.000 ms</strong></div>
          </div>
        </div>
        <div class="tel-card" id="tel-dwa">
          <div class="tel-title"><span>原始折线 + DWA</span><span class="badge" id="dwa-badge">--</span></div>
          <div class="kv">
            <div><span>线速度 v</span><strong id="dwa-v">0.00 m/s</strong></div>
            <div><span>角速度 w</span><strong id="dwa-w">0.00 rad/s</strong></div>
            <div><span>当前净距</span><strong id="dwa-clr">0.000 m</strong></div>
            <div><span>最小净距</span><strong id="dwa-min-clr">0.000 m</strong></div>
            <div><span>路径长 / 曲率</span><strong id="dwa-path">--</strong></div>
            <div><span>状态</span><strong id="dwa-st">IDLE</strong></div>
          </div>
        </div>
        <div class="tel-card" id="tel-smdwa">
          <div class="tel-title"><span>膨胀层平滑路径 + DWA</span><span class="badge" id="smdwa-badge">--</span></div>
          <div class="kv">
            <div><span>线速度 v</span><strong id="smdwa-v">0.00 m/s</strong></div>
            <div><span>角速度 w</span><strong id="smdwa-w">0.00 rad/s</strong></div>
            <div><span>当前净距</span><strong id="smdwa-clr">0.000 m</strong></div>
            <div><span>最小净距</span><strong id="smdwa-min-clr">0.000 m</strong></div>
            <div><span>路径长 / 曲率</span><strong id="smdwa-path">--</strong></div>
            <div><span>平滑 / 状态</span><strong id="smdwa-st">IDLE</strong></div>
          </div>
        </div>
      </div>
    </section>

    <section class="card" aria-label="基准汇总与分场景对比表">
      <div class="stage-head" style="border-radius: 10px 10px 0 0; margin: -14px -14px 12px;">
        <span>汇总与分场景指标对比（点击行可直达对应场景）</span>
      </div>
      <div class="table-scroll">
        <table>
          <thead>
            <tr>
              <th scope="col">方案</th>
              <th scope="col">到达率</th>
              <th scope="col">无碰撞到达率</th>
              <th scope="col">均值路径长</th>
              <th scope="col">最大曲率（均值/最差）</th>
              <th scope="col">最小安全裕度（最差/均值）</th>
              <th scope="col">平滑耗时</th>
              <th scope="col">单拍耗时</th>
            </tr>
          </thead>
          <tbody id="summary-body"></tbody>
        </table>
      </div>
      <div class="table-scroll" style="margin-top: 12px;">
        <table>
          <thead>
            <tr>
              <th scope="col">场景</th>
              <th scope="col">原始 DWA（总长 / 曲率 / 裕度）</th>
              <th scope="col">平滑 DWA（总长 / 曲率 / 裕度）</th>
              <th scope="col">原始 DWA 结果</th>
              <th scope="col">平滑 DWA 结果</th>
              <th scope="col">平滑耗时</th>
              <th scope="col">平滑状态</th>
            </tr>
          </thead>
          <tbody id="detail-body"></tbody>
        </table>
      </div>
    </section>
  </main>

  <div class="sr-only" id="live-region" aria-live="polite" aria-atomic="true"></div>
  <footer>离线单文件生成（零外部 CDN / 零网络请求） · 由 src/benchmark_planners.py --html 导出</footer>
</div>

<div class="modal-backdrop" id="help-modal" role="dialog" aria-modal="true" aria-labelledby="help-title">
  <div class="modal">
    <h2 id="help-title">键盘快捷键</h2>
    <div class="shortcut-list">
      <div><span>播放 / 暂停</span><span class="kbd">Space</span></div>
      <div><span>单步前后</span><span class="kbd">← / →</span></div>
      <div><span>快进 10 帧</span><span class="kbd">Shift + ←/→</span></div>
      <div><span>重置回放</span><span class="kbd">R</span></div>
      <div><span>切换场景 1-6</span><span class="kbd">1 - 6</span></div>
      <div><span>叠加 / 并排视图</span><span class="kbd">M</span></div>
      <div><span>显示历史轨迹</span><span class="kbd">T</span></div>
      <div><span>显示安全裕度圈</span><span class="kbd">A</span></div>
      <div><span>显示 DWA 预测弧</span><span class="kbd">L</span></div>
      <div><span>显示平滑参考路径</span><span class="kbd">S</span></div>
      <div><span>显示膨胀代价热力图</span><span class="kbd">I</span></div>
      <div><span>深浅色主题</span><span class="kbd">D</span></div>
      <div><span>打开/关闭帮助</span><span class="kbd">? / Esc</span></div>
    </div>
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
  const SCENARIOS = DATA.scenarios || [];
  const REDUCED_MOTION = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  const state = {
    scenarioIdx: 0,
    frame: 0,
    playing: false,
    speed: 1,
    split: false,
    showTrails: true,
    showMargin: true,
    showArc: true,
    showSmoothPath: true,
    showInflation: true,
    theme: "dark",
    lastTick: 0,
    accum: 0,
    lastFocusBeforeModal: null,
  };

  try {
    const saved = localStorage.getItem("dwa_viewer_theme");
    if (saved === "light" || saved === "dark") {
      state.theme = saved;
    } else if (window.matchMedia && window.matchMedia("(prefers-color-scheme: light)").matches) {
      state.theme = "light";
    }
  } catch (_err) {}

  const el = {
    nav: document.getElementById("scenario-nav"),
    desc: document.getElementById("scenario-desc"),
    grid: document.getElementById("canvas-grid"),
    boxPrimary: document.getElementById("box-primary"),
    boxSecondary: document.getElementById("box-secondary"),
    stageLabelPrimary: document.getElementById("stage-label-primary"),
    cPrimary: document.getElementById("canvas-primary"),
    cSecondary: document.getElementById("canvas-secondary"),
    btnPlay: document.getElementById("btn-play"),
    btnPrev: document.getElementById("btn-prev"),
    btnNext: document.getElementById("btn-next"),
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
    tglTrails: document.getElementById("tgl-trails"),
    tglMargin: document.getElementById("tgl-margin"),
    tglArc: document.getElementById("tgl-arc"),
    tglSmoothPath: document.getElementById("tgl-smooth-path"),
    tglInflation: document.getElementById("tgl-inflation"),
    summaryBody: document.getElementById("summary-body"),
    detailBody: document.getElementById("detail-body"),
    live: document.getElementById("live-region"),
    modal: document.getElementById("help-modal"),
  };

  function announce(msg) {
    el.live.textContent = "";
    window.setTimeout(() => { el.live.textContent = msg; }, 20);
  }

  function cssVar(name) {
    return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  }

  function applyTheme() {
    document.documentElement.setAttribute("data-theme", state.theme);
    const isLight = state.theme === "light";
    el.btnTheme.setAttribute("aria-pressed", String(isLight));
    el.btnTheme.firstChild.textContent = isLight ? "深色主题 " : "浅色主题 ";
    try { localStorage.setItem("dwa_viewer_theme", state.theme); } catch (_err) {}
    draw();
  }

  function currentScenario() {
    return SCENARIOS[state.scenarioIdx];
  }

  function maxFrames(sc) {
    const pp = sc.runs["Pure Pursuit"].frames.length;
    const dwa = sc.runs["DWA"].frames.length;
    const sm = sc.runs["Smoothed + DWA"] ? sc.runs["Smoothed + DWA"].frames.length : 0;
    return Math.max(pp, dwa, sm);
  }

  function frameAt(run, idx) {
    const arr = run.frames;
    return arr[Math.min(idx, arr.length - 1)];
  }

  function computeBounds(sc) {
    if (sc.name === "static_furniture") {
      return { minX: -4.2, maxX: 4.2, minY: -4.2, maxY: 4.2 };
    }
    let minX = sc.goal[0], maxX = sc.goal[0], minY = sc.goal[1], maxY = sc.goal[1];
    sc.path.forEach((pt) => {
      minX = Math.min(minX, pt[0]); maxX = Math.max(maxX, pt[0]);
      minY = Math.min(minY, pt[1]); maxY = Math.max(maxY, pt[1]);
    });
    ["Pure Pursuit", "DWA", "Smoothed + DWA"].forEach((name) => {
      if (!sc.runs[name]) return;
      sc.runs[name].frames.forEach((f) => {
        minX = Math.min(minX, f.p[0]); maxX = Math.max(maxX, f.p[0]);
        minY = Math.min(minY, f.p[1]); maxY = Math.max(maxY, f.p[1]);
      });
    });
    const pad = 1.0;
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
    return {
      scale,
      x: (wx) => w * 0.5 + (wx - cx) * scale,
      y: (wy) => h * 0.5 - (wy - cy) * scale,
    };
  }

  function drawSceneOnCanvas(canvas, mode) {
    const sc = currentScenario();
    const { ctx, w, h } = prepCanvas(canvas);
    const bounds = computeBounds(sc);
    const map = makeMapper(bounds, w, h);

    ctx.fillStyle = cssVar("--canvas-bg");
    ctx.fillRect(0, 0, w, h);

    // 可选：静态膨胀代价层热力图（Nav2 指数衰减可视化）
    const cm = state.showInflation ? COSTMAPS[sc.costmap_id] : null;
    if (cm && cm.grid) {
      const cellPx = cm.resolution * map.scale;
      for (let j = 0; j < cm.height; j++) {
        const row = cm.grid[j];
        const wyTop = cm.origin_y + (j + 1) * cm.resolution;
        const py = map.y(wyTop);
        if (py + cellPx < 0 || py > h) continue;
        for (let i = 0; i < cm.width; i++) {
          const val = row[i];
          if (val <= 1 || val >= 100) continue;
          const wxLeft = cm.origin_x + i * cm.resolution;
          const px = map.x(wxLeft);
          if (px + cellPx < 0 || px > w) continue;
          const alpha = Math.min(0.45, (val / 100) * 0.42);
          if (val >= 98) {
            ctx.fillStyle = "rgba(251, 113, 133, " + (alpha + 0.14).toFixed(3) + ")";
          } else if (val >= 45) {
            ctx.fillStyle = "rgba(245, 158, 11, " + alpha.toFixed(3) + ")";
          } else {
            ctx.fillStyle = "rgba(56, 189, 248, " + alpha.toFixed(3) + ")";
          }
          ctx.fillRect(px, py, cellPx + 0.5, cellPx + 0.5);
        }
      }
    }

    // 世界坐标网格（0.5 m 间距）
    ctx.strokeStyle = cssVar("--grid");
    ctx.lineWidth = 1;
    const gx0 = Math.floor(bounds.minX * 2) / 2;
    const gy0 = Math.floor(bounds.minY * 2) / 2;
    ctx.beginPath();
    for (let gx = gx0; gx <= bounds.maxX; gx += 0.5) {
      const px = map.x(gx);
      ctx.moveTo(px, 0); ctx.lineTo(px, h);
    }
    for (let gy = gy0; gy <= bounds.maxY; gy += 0.5) {
      const py = map.y(gy);
      ctx.moveTo(0, py); ctx.lineTo(w, py);
    }
    ctx.stroke();

    // 房间墙壁
    ctx.fillStyle = cssVar("--wall");
    WALLS.forEach((b) => {
      const x0 = map.x(b[0]), y0 = map.y(b[3]);
      ctx.fillRect(x0, y0, (b[1] - b[0]) * map.scale, (b[3] - b[2]) * map.scale);
    });

    // 原始折线参考路径
    ctx.save();
    ctx.strokeStyle = cssVar("--text-muted");
    ctx.globalAlpha = 0.55;
    ctx.setLineDash([5, 5]);
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    sc.path.forEach((pt, i) => {
      if (i === 0) ctx.moveTo(map.x(pt[0]), map.y(pt[1]));
      else ctx.lineTo(map.x(pt[0]), map.y(pt[1]));
    });
    ctx.stroke();
    ctx.restore();

    // 膨胀层平滑参考路径
    if (state.showSmoothPath && sc.smoothed_path && sc.smoothed_path.length > 1) {
      ctx.save();
      ctx.strokeStyle = cssVar("--smdwa");
      ctx.globalAlpha = 0.72;
      ctx.setLineDash([2, 3]);
      ctx.lineWidth = 2.0;
      ctx.beginPath();
      sc.smoothed_path.forEach((pt, i) => {
        if (i === 0) ctx.moveTo(map.x(pt[0]), map.y(pt[1]));
        else ctx.lineTo(map.x(pt[0]), map.y(pt[1]));
      });
      ctx.stroke();
      ctx.restore();
    }

    // 目标区域
    const goalR = META.goal_tol * map.scale;
    ctx.save();
    ctx.strokeStyle = cssVar("--ok");
    ctx.fillStyle = cssVar("--ok");
    ctx.globalAlpha = 0.16;
    ctx.beginPath();
    ctx.arc(map.x(sc.goal[0]), map.y(sc.goal[1]), goalR, 0, Math.PI * 2);
    ctx.fill();
    ctx.globalAlpha = 0.9;
    ctx.lineWidth = 2;
    ctx.stroke();
    ctx.restore();

    const refRun = mode === "pp" ? sc.runs["Pure Pursuit"] : sc.runs["DWA"];
    const refFrame = frameAt(refRun, state.frame);

    // 障碍物（家具 AABB + 动态圆）
    ctx.fillStyle = cssVar("--obs");
    refFrame.obs.forEach((ob) => {
      if (ob.length === 4) {
        const x0 = map.x(ob[0]), y0 = map.y(ob[3]);
        ctx.globalAlpha = 0.85;
        ctx.fillRect(x0, y0, (ob[1] - ob[0]) * map.scale, (ob[3] - ob[2]) * map.scale);
        ctx.globalAlpha = 1;
      } else if (ob.length === 3) {
        ctx.save();
        ctx.fillStyle = cssVar("--danger");
        ctx.globalAlpha = 0.28;
        ctx.beginPath();
        ctx.arc(map.x(ob[0]), map.y(ob[1]), ob[2] * map.scale, 0, Math.PI * 2);
        ctx.fill();
        ctx.globalAlpha = 0.95;
        ctx.strokeStyle = cssVar("--danger");
        ctx.lineWidth = 2;
        ctx.stroke();
        ctx.restore();
      }
    });

    function drawRobot(runName, color, dashed) {
      const run = sc.runs[runName];
      const f = frameAt(run, state.frame);
      if (state.showTrails) {
        ctx.save();
        ctx.strokeStyle = color;
        ctx.lineWidth = dashed ? 2.4 : 3.0;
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
      }
      if ((runName === "DWA" || runName === "Smoothed + DWA") && state.showArc && f.arc && f.arc.length > 1) {
        ctx.save();
        ctx.strokeStyle = color;
        ctx.globalAlpha = 0.55;
        ctx.lineWidth = 2.2;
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
        ctx.globalAlpha = f.clr <= 0 ? 0.9 : 0.35;
        ctx.lineWidth = f.clr <= 0 ? 2.6 : 1.4;
        ctx.setLineDash([4, 4]);
        ctx.beginPath();
        ctx.arc(rx, ry, (META.robot_radius + META.safety_margin) * map.scale, 0, Math.PI * 2);
        ctx.stroke();
        ctx.restore();
      }
      ctx.save();
      ctx.fillStyle = f.clr <= 0 ? cssVar("--danger") : color;
      ctx.strokeStyle = "#ffffff";
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      ctx.arc(rx, ry, rr, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
      // 车头朝向箭头
      ctx.beginPath();
      ctx.moveTo(rx, ry);
      ctx.lineTo(rx + Math.cos(f.p[2]) * rr * 1.15, ry - Math.sin(f.p[2]) * rr * 1.15);
      ctx.strokeStyle = "#ffffff";
      ctx.lineWidth = 2.2;
      ctx.stroke();
      ctx.restore();
    }

    if (mode === "both" || mode === "pp") {
      drawRobot("Pure Pursuit", cssVar("--pp"), true);
    }
    if (mode === "both" || mode === "dwa") {
      drawRobot("DWA", cssVar("--dwa"), false);
    }
    if ((mode === "both" || mode === "smdwa") && sc.runs["Smoothed + DWA"]) {
      drawRobot("Smoothed + DWA", cssVar("--smdwa"), false);
    }
  }

  function updateTelemetry() {
    const sc = currentScenario();
    const total = maxFrames(sc) - 1;
    const ppRun = sc.runs["Pure Pursuit"];
    const dwaRun = sc.runs["DWA"];
    const smRun = sc.runs["Smoothed + DWA"] || dwaRun;
    const ppF = frameAt(ppRun, state.frame);
    const dwaF = frameAt(dwaRun, state.frame);
    const smF = frameAt(smRun, state.frame);

    el.scrubber.max = String(total);
    el.scrubber.value = String(state.frame);
    el.timeReadout.textContent = "t = " + (state.frame * META.dt).toFixed(1) + " s / " + (total * META.dt).toFixed(1) + " s";
    el.frameReadout.textContent = "帧 " + state.frame + " / " + total;

    const ppBadge = document.getElementById("pp-badge");
    ppBadge.textContent = ppRun.collided ? "碰撞" : (ppRun.reached ? "安全到达" : "未到达");
    ppBadge.className = "badge " + (ppRun.collided ? "badge-danger" : (ppRun.reached ? "badge-ok" : "badge-warn"));
    document.getElementById("pp-v").textContent = ppF.v.toFixed(2) + " m/s";
    document.getElementById("pp-w").textContent = ppF.w.toFixed(2) + " rad/s";
    document.getElementById("pp-clr").textContent = ppF.clr.toFixed(3) + " m";
    document.getElementById("pp-min-clr").textContent = ppRun.min_clearance_m.toFixed(3) + " m";
    document.getElementById("pp-path").textContent = (ppRun.path_length_m || 0).toFixed(2) + "m / " + (ppRun.path_max_curvature || 0).toFixed(2);
    document.getElementById("pp-ms").textContent = ppRun.avg_time_ms.toFixed(3) + " ms";

    const dwaBadge = document.getElementById("dwa-badge");
    dwaBadge.textContent = dwaRun.collided ? "碰撞" : (dwaRun.reached ? "安全到达" : "未到达");
    dwaBadge.className = "badge " + (dwaRun.collided ? "badge-danger" : (dwaRun.reached ? "badge-ok" : "badge-warn"));
    document.getElementById("dwa-v").textContent = dwaF.v.toFixed(2) + " m/s";
    document.getElementById("dwa-w").textContent = dwaF.w.toFixed(2) + " rad/s";
    document.getElementById("dwa-clr").textContent = dwaF.clr.toFixed(3) + " m";
    document.getElementById("dwa-min-clr").textContent = dwaRun.min_clearance_m.toFixed(3) + " m";
    document.getElementById("dwa-path").textContent = (dwaRun.path_length_m || 0).toFixed(2) + "m / " + (dwaRun.path_max_curvature || 0).toFixed(2);
    document.getElementById("dwa-st").textContent = dwaF.st;

    const smBadge = document.getElementById("smdwa-badge");
    smBadge.textContent = smRun.collided ? "碰撞" : (smRun.reached ? "安全到达" : "未到达");
    smBadge.className = "badge " + (smRun.collided ? "badge-danger" : (smRun.reached ? "badge-ok" : "badge-warn"));
    document.getElementById("smdwa-v").textContent = smF.v.toFixed(2) + " m/s";
    document.getElementById("smdwa-w").textContent = smF.w.toFixed(2) + " rad/s";
    document.getElementById("smdwa-clr").textContent = smF.clr.toFixed(3) + " m";
    document.getElementById("smdwa-min-clr").textContent = smRun.min_clearance_m.toFixed(3) + " m";
    document.getElementById("smdwa-path").textContent = (smRun.path_length_m || 0).toFixed(2) + "m / " + (smRun.path_max_curvature || 0).toFixed(2);
    document.getElementById("smdwa-st").textContent = (smRun.smooth_time_ms || 0).toFixed(1) + "ms / " + smF.st;
  }

  function renderTickMarks() {
    const sc = currentScenario();
    const total = Math.max(1, maxFrames(sc) - 1);
    el.tickMarks.textContent = "";
    const checkRun = sc.runs["Smoothed + DWA"] || sc.runs["DWA"];
    const dwaFrames = checkRun.frames;
    const step = Math.max(1, Math.floor(dwaFrames.length / 80));
    for (let i = 0; i < dwaFrames.length; i += step) {
      if (dwaFrames[i].clr <= 0) {
        const mark = document.createElement("span");
        mark.className = "tick-dot";
        mark.style.left = ((i / total) * 100).toFixed(2) + "%";
        el.tickMarks.appendChild(mark);
      }
    }
  }

  function draw() {
    if (state.split) {
      drawSceneOnCanvas(el.cPrimary, "dwa");
      drawSceneOnCanvas(el.cSecondary, "smdwa");
    } else {
      drawSceneOnCanvas(el.cPrimary, "both");
    }
    updateTelemetry();
  }

  function setPlaying(flag) {
    state.playing = flag;
    el.btnPlay.setAttribute("aria-pressed", String(flag));
    el.btnPlay.firstChild.textContent = flag ? "暂停 " : "播放 ";
    if (flag) {
      const sc = currentScenario();
      if (state.frame >= maxFrames(sc) - 1) state.frame = 0;
      state.lastTick = performance.now();
    }
    announce(flag ? "开始回放" : "已暂停");
  }

  function selectScenario(idx) {
    if (idx < 0 || idx >= SCENARIOS.length) return;
    state.scenarioIdx = idx;
    state.frame = 0;
    const sc = currentScenario();
    el.desc.textContent = sc.name + " — " + sc.description;
    el.cPrimary.setAttribute("aria-label", sc.name + " 场景轨迹回放画布");
    Array.from(el.nav.children).forEach((btn, i) => {
      btn.setAttribute("aria-pressed", String(i === idx));
    });
    Array.from(el.detailBody.children).forEach((tr, i) => {
      tr.classList.toggle("active-row", i === idx);
    });
    renderTickMarks();
    draw();
    announce("已切换到场景 " + (idx + 1) + "：" + sc.description);
  }

  function toggleSplit() {
    state.split = !state.split;
    el.grid.classList.toggle("split", state.split);
    el.boxSecondary.hidden = !state.split;
    el.btnMode.setAttribute("aria-pressed", String(state.split));
    el.btnMode.firstChild.textContent = state.split ? "叠加视图 " : "并排视图 ";
    el.stageLabelPrimary.textContent = state.split
      ? "原始折线 + DWA（对照）"
      : "叠加对比视图（PP 虚线 / 原始 DWA 天蓝 / 平滑 DWA 青绿）";
    draw();
    announce(state.split ? "已切换为并排对比视图" : "已切换为叠加对比视图");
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

  function buildTablesAndNav() {
    SCENARIOS.forEach((sc, idx) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "chip";
      btn.textContent = (idx + 1) + ". " + sc.name;
      btn.setAttribute("aria-pressed", String(idx === 0));
      btn.addEventListener("click", () => selectScenario(idx));
      el.nav.appendChild(btn);
    });

    (DATA.summaries || []).forEach((s) => {
      const tr = document.createElement("tr");
      const cells = [
        s.planner,
        s.arrival_rate_pct.toFixed(1) + "% (" + s.reached + "/" + s.scenarios + ")",
        s.safe_arrival_rate_pct.toFixed(1) + "% (" + s.safe_reached + "/" + s.scenarios + ")",
        (s.avg_path_length_m || 0).toFixed(3) + " m",
        (s.path_max_curvature_mean || 0).toFixed(3) + " / " + (s.path_max_curvature_worst || 0).toFixed(3),
        s.min_clearance_worst_m.toFixed(3) + " / " + s.min_clearance_mean_m.toFixed(3) + " m",
        (s.avg_smooth_time_ms || 0).toFixed(2) + " ms",
        s.avg_time_ms.toFixed(3) + " ms",
      ];
      cells.forEach((txt) => {
        const td = document.createElement("td");
        td.textContent = txt;
        tr.appendChild(td);
      });
      el.summaryBody.appendChild(tr);
    });

    SCENARIOS.forEach((sc, idx) => {
      const tr = document.createElement("tr");
      tr.tabIndex = 0;
      tr.setAttribute("role", "button");
      tr.setAttribute("aria-label", "查看场景 " + sc.name);
      const dwa = sc.runs["DWA"];
      const sm = sc.runs["Smoothed + DWA"] || dwa;
      const cells = [
        sc.name,
        (dwa.path_length_m || 0).toFixed(2) + "m / " + (dwa.path_max_curvature || 0).toFixed(2) + " / " + dwa.min_clearance_m.toFixed(3) + "m",
        (sm.path_length_m || 0).toFixed(2) + "m / " + (sm.path_max_curvature || 0).toFixed(2) + " / " + sm.min_clearance_m.toFixed(3) + "m",
        (dwa.reached ? "到达" : "未达") + " / " + (dwa.collided ? "碰撞" : "零碰"),
        (sm.reached ? "到达" : "未达") + " / " + (sm.collided ? "碰撞" : "零碰"),
        (sm.smooth_time_ms || 0).toFixed(2) + " ms",
        sm.smooth_status || "RAW",
      ];
      cells.forEach((txt) => {
        const td = document.createElement("td");
        td.textContent = txt;
        tr.appendChild(td);
      });
      tr.addEventListener("click", () => selectScenario(idx));
      tr.addEventListener("keydown", (ev) => {
        if (ev.key === "Enter" || ev.key === " ") {
          ev.preventDefault();
          selectScenario(idx);
        }
      });
      el.detailBody.appendChild(tr);
    });
  }

  function stepFrame(delta) {
    setPlaying(false);
    const total = maxFrames(currentScenario()) - 1;
    state.frame = Math.max(0, Math.min(total, state.frame + delta));
    draw();
  }

  el.btnPlay.addEventListener("click", () => setPlaying(!state.playing));
  el.btnPrev.addEventListener("click", () => stepFrame(-1));
  el.btnNext.addEventListener("click", () => stepFrame(1));
  el.btnReset.addEventListener("click", () => { setPlaying(false); state.frame = 0; draw(); });
  el.btnMode.addEventListener("click", toggleSplit);
  el.btnTheme.addEventListener("click", () => {
    state.theme = state.theme === "dark" ? "light" : "dark";
    applyTheme();
  });
  el.btnHelp.addEventListener("click", openHelp);
  el.btnCloseHelp.addEventListener("click", closeHelp);
  el.modal.addEventListener("click", (ev) => { if (ev.target === el.modal) closeHelp(); });
  el.selSpeed.addEventListener("change", () => { state.speed = parseFloat(el.selSpeed.value) || 1; });
  el.scrubber.addEventListener("input", () => {
    setPlaying(false);
    state.frame = parseInt(el.scrubber.value, 10) || 0;
    draw();
  });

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
  bindToggle(el.tglSmoothPath, "showSmoothPath");
  bindToggle(el.tglInflation, "showInflation");

  document.addEventListener("keydown", (ev) => {
    const tag = (ev.target && ev.target.tagName) || "";
    const inInput = tag === "INPUT" || tag === "SELECT" || tag === "TEXTAREA";
    if (ev.key === "Escape") {
      if (el.modal.classList.contains("open")) { ev.preventDefault(); closeHelp(); }
      return;
    }
    if (inInput) return;
    if (ev.key === " ") { ev.preventDefault(); setPlaying(!state.playing); }
    else if (ev.key === "ArrowLeft") { ev.preventDefault(); stepFrame(ev.shiftKey ? -10 : -1); }
    else if (ev.key === "ArrowRight") { ev.preventDefault(); stepFrame(ev.shiftKey ? 10 : 1); }
    else if (ev.key === "r" || ev.key === "R") { state.frame = 0; setPlaying(false); draw(); }
    else if (ev.key === "m" || ev.key === "M") { toggleSplit(); }
    else if (ev.key === "t" || ev.key === "T") { el.tglTrails.click(); }
    else if (ev.key === "a" || ev.key === "A") { el.tglMargin.click(); }
    else if (ev.key === "l" || ev.key === "L") { el.tglArc.click(); }
    else if (ev.key === "s" || ev.key === "S") { el.tglSmoothPath.click(); }
    else if (ev.key === "i" || ev.key === "I") { el.tglInflation.click(); }
    else if (ev.key === "d" || ev.key === "D") { el.btnTheme.click(); }
    else if (ev.key === "?" || ev.key === "h" || ev.key === "H") {
      if (el.modal.classList.contains("open")) closeHelp();
      else openHelp();
    } else if (/^[1-9]$/.test(ev.key)) {
      const idx = parseInt(ev.key, 10) - 1;
      if (idx < SCENARIOS.length) selectScenario(idx);
    }
  });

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
        draw();
        if (state.frame >= total) {
          setPlaying(false);
        }
      }
    }
    requestAnimationFrame(loop);
  }

  buildTablesAndNav();
  applyTheme();
  selectScenario(0);
  if (typeof ResizeObserver !== "undefined") {
    const ro = new ResizeObserver(() => draw());
    ro.observe(el.grid);
  } else {
    window.addEventListener("resize", draw);
  }
  if (!REDUCED_MOTION) {
    state.lastTick = performance.now();
  }
  requestAnimationFrame(loop);
})();
</script>
</body>
</html>
"""


def export_html_viewer(payload: dict[str, Any], output_path: str | pathlib.Path) -> pathlib.Path:
    """将对比基准回放数据注入零依赖模板，生成离线单文件交互式 HTML 回放器。"""
    # 转义 </ 以避免 JSON 字符串意外闭合 <script> 标签
    safe_json = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    html = _HTML_TEMPLATE.replace("__BENCH_PAYLOAD__", safe_json)
    out = pathlib.Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    return out
