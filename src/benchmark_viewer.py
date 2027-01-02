"""零外部依赖、中英双语离线交互回放器生成器（支持 v3 动态行人 + GPU-MPPI 采样束）。

功能特性：
- 零外部 CDN / 零网络请求（HTML 中不出现任何 http:// 或 https:// 外链）；
- 完整中英双语切换（btn-lang + localStorage 持久化），键集合 100% 对称；
- 双场景套组切换：
  1) 经典 6 场景对照（Pure Pursuit / 原始 DWA / 膨胀层平滑路径 + DWA）；
  2) v3 动态行人 8 场景对照（纯 DWA / 平滑 + DWA / GPU-MPPI，含恒速与往返行人速度箭头）；
- 图层开关：历史轨迹、安全裕度圈、预测弧、MPPI 并行采样束热力可视化、平滑参考路径、
  膨胀代价热力图、动态行人速度矢量；
- 内嵌 RTX 5090 GPU 1 实测基准看板（动态对比、256/1024/4096 采样规模缩放与批量多环境吞吐）；
- 响应式（360px 窄屏可用）、深浅色主题、完整键盘快捷键与无障碍语义。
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
<title>Isaac Sweeper v3 · DWA / Smoothed+DWA / GPU-MPPI 离线交互回放器</title>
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
  .wrap { max-width: 1300px; margin: 0 auto; padding: 16px; }
  header.topbar {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    margin-bottom: 12px;
  }
  .brand h1 { margin: 0; font-size: clamp(1.12rem, 2.2vw, 1.55rem); letter-spacing: -0.01em; }
  .brand p { margin: 2px 0 0; color: var(--text-muted); font-size: 0.88rem; }
  .top-actions { display: flex; flex-wrap: wrap; gap: 8px; }
  .btn, .chip, select {
    appearance: none;
    border: 1px solid var(--border);
    background: var(--surface);
    color: var(--text);
    border-radius: 10px;
    min-height: 44px;
    padding: 8px 13px;
    font: inherit;
    font-size: 0.86rem;
    font-weight: 600;
    cursor: pointer;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    gap: 6px;
    text-decoration: none;
    transition: border-color 0.15s ease, background 0.15s ease;
  }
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
  .btn-primary { background: var(--dwa); color: #06121f; border-color: var(--dwa); }
  [data-theme="light"] .btn-primary { color: #ffffff; }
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
    font-size: 0.84rem;
    font-weight: 600;
    gap: 8px;
    flex-wrap: wrap;
  }
  .legend { display: inline-flex; flex-wrap: wrap; gap: 10px; font-size: 0.8rem; color: var(--text-muted); }
  .dot { display: inline-block; width: 10px; height: 10px; border-radius: 50%; vertical-align: middle; margin-right: 4px; }
  .dot-pp { background: var(--pp); }
  .dot-dwa { background: var(--dwa); }
  .dot-smdwa { background: var(--smdwa); }
  .dot-mppi { background: var(--mppi); }
  .dot-col { background: var(--danger); }
  canvas { display: block; width: 100%; height: 410px; touch-action: manipulation; }
  .controls { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; margin-top: 12px; }
  .timeline-wrap { flex: 1 1 220px; display: flex; flex-direction: column; gap: 4px; min-width: 180px; }
  .timeline-meta { display: flex; justify-content: space-between; font-size: 0.8rem; color: var(--text-muted); font-variant-numeric: tabular-nums; }
  .scrubber-box { position: relative; display: flex; align-items: center; min-height: 32px; }
  input[type="range"] { width: 100%; min-height: 32px; accent-color: var(--dwa); cursor: pointer; margin: 0; }
  .tick-marks { position: absolute; left: 6px; right: 6px; bottom: 0; height: 5px; pointer-events: none; }
  .tick-dot { position: absolute; width: 3px; height: 5px; border-radius: 2px; background: var(--danger); transform: translateX(-50%); }
  .telemetry { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 10px; margin-top: 12px; }
  .tel-card { background: var(--surface-2); border: 1px solid var(--border); border-radius: 10px; padding: 10px 12px; }
  .tel-title { display: flex; align-items: center; justify-content: space-between; font-weight: 700; font-size: 0.88rem; margin-bottom: 6px; gap: 6px; }
  .badge { font-size: 0.72rem; font-weight: 700; padding: 2px 8px; border-radius: 999px; border: 1px solid currentColor; white-space: nowrap; }
  .badge-ok { color: var(--ok); }
  .badge-danger { color: var(--danger); }
  .badge-warn { color: var(--pp); }
  .kv { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 6px; font-size: 0.81rem; font-variant-numeric: tabular-nums; }
  .kv span { display: block; color: var(--text-muted); font-size: 0.72rem; }
  .gpu-banner {
    display: flex; flex-wrap: wrap; gap: 8px 16px; align-items: center;
    padding: 10px 12px; border-radius: 10px; background: var(--surface-2);
    border: 1px solid var(--border); font-size: 0.84rem; margin-bottom: 12px;
  }
  .gpu-pill {
    padding: 2px 9px; border-radius: 999px; font-weight: 700; font-size: 0.76rem;
    background: rgba(167, 139, 250, 0.16); color: var(--mppi); border: 1px solid rgba(167, 139, 250, 0.45);
  }
  .section-subhead { margin: 12px 0 6px; font-size: 0.9rem; font-weight: 700; color: var(--text); }
  .table-scroll { overflow-x: auto; -webkit-overflow-scrolling: touch; }
  table { width: 100%; border-collapse: collapse; min-width: 660px; font-size: 0.84rem; font-variant-numeric: tabular-nums; }
  th, td { text-align: left; padding: 8px 10px; border-bottom: 1px solid var(--border); }
  th { color: var(--text-muted); font-weight: 700; background: var(--surface-2); }
  tbody tr { cursor: pointer; }
  tbody tr:hover { background: var(--surface-2); }
  tbody tr.active-row { background: rgba(56, 189, 248, 0.14); }
  .sr-only { position: absolute; width: 1px; height: 1px; padding: 0; margin: -1px; overflow: hidden; clip: rect(0, 0, 0, 0); white-space: nowrap; border: 0; }
  .modal-backdrop { position: fixed; inset: 0; background: rgba(2, 6, 23, 0.72); display: none; align-items: center; justify-content: center; padding: 16px; z-index: 100; }
  .modal-backdrop.open { display: flex; }
  .modal { background: var(--surface); border: 1px solid var(--border); border-radius: var(--radius); max-width: 540px; width: 100%; padding: 18px; box-shadow: var(--shadow); }
  .modal h2 { margin: 0 0 10px; font-size: 1.1rem; }
  .shortcut-list { display: grid; grid-template-columns: 1fr 1fr; gap: 8px 14px; font-size: 0.85rem; margin-bottom: 14px; }
  .shortcut-list div { display: flex; align-items: center; justify-content: space-between; gap: 6px; padding: 4px 0; border-bottom: 1px dashed var(--border); }
  footer { text-align: center; color: var(--text-muted); font-size: 0.8rem; padding: 12px 0 20px; }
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
<a class="skip-link" href="#main-content" id="skip-link">跳至主内容</a>
<div class="wrap">
  <header class="topbar">
    <div class="brand">
      <h1 id="page-title">Isaac Sweeper v3 · DWA / 平滑 DWA / GPU-MPPI 交互回放器</h1>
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
    <button type="button" class="chip" id="tgl-dynamic-mode" aria-pressed="false"><span id="lbl-dyn-mode">动态行人模式（v3 GPU-MPPI）</span> <span class="kbd">G</span></button>
    <span id="suite-hint" style="font-size:0.82rem;color:var(--text-muted);">当前：经典 6 场景对照（Pure Pursuit / DWA / Smoothed + DWA）</span>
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
          <canvas id="canvas-primary" role="img" aria-label="轨迹回放画布"></canvas>
        </div>
        <div class="stage-box" id="box-secondary" hidden>
          <div class="stage-head">
            <span id="stage-label-secondary">Smoothed + DWA</span>
            <span class="legend" id="legend-secondary"></span>
          </div>
          <canvas id="canvas-secondary" role="img" aria-label="对照方案独立轨迹回放画布"></canvas>
        </div>
      </div>

      <div class="controls" role="group" aria-label="回放控制">
        <button type="button" class="btn btn-primary" id="btn-play" aria-pressed="false"><span id="lbl-play">播放</span> <span class="kbd">Space</span></button>
        <button type="button" class="btn" id="btn-prev"><span id="lbl-prev">上一帧</span> <span class="kbd">←</span></button>
        <button type="button" class="btn" id="btn-next"><span id="lbl-next">下一帧</span> <span class="kbd">→</span></button>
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
      </div>

      <div class="telemetry">
        <div class="tel-card">
          <div class="tel-title"><span id="card0-title">Pure Pursuit</span><span class="badge" id="c0-badge">--</span></div>
          <div class="kv">
            <div><span data-i18n="kv.v">线速度 v</span><strong id="c0-v">0.00 m/s</strong></div>
            <div><span data-i18n="kv.w">角速度 w</span><strong id="c0-w">0.00 rad/s</strong></div>
            <div><span data-i18n="kv.clr">当前净距</span><strong id="c0-clr">0.000 m</strong></div>
            <div><span data-i18n="kv.minClr">最小净距</span><strong id="c0-min-clr">0.000 m</strong></div>
            <div><span data-i18n="kv.tArr">时长 / 步数</span><strong id="c0-extra">--</strong></div>
            <div><span data-i18n="kv.ms">平均耗时</span><strong id="c0-ms">0.000 ms</strong></div>
          </div>
        </div>
        <div class="tel-card">
          <div class="tel-title"><span id="card1-title">DWA</span><span class="badge" id="c1-badge">--</span></div>
          <div class="kv">
            <div><span data-i18n="kv.v">线速度 v</span><strong id="c1-v">0.00 m/s</strong></div>
            <div><span data-i18n="kv.w">角速度 w</span><strong id="c1-w">0.00 rad/s</strong></div>
            <div><span data-i18n="kv.clr">当前净距</span><strong id="c1-clr">0.000 m</strong></div>
            <div><span data-i18n="kv.minClr">最小净距</span><strong id="c1-min-clr">0.000 m</strong></div>
            <div><span data-i18n="kv.tArr">时长 / 步数</span><strong id="c1-extra">--</strong></div>
            <div><span data-i18n="kv.st">状态</span><strong id="c1-st">IDLE</strong></div>
          </div>
        </div>
        <div class="tel-card">
          <div class="tel-title"><span id="card2-title">Smoothed + DWA</span><span class="badge" id="c2-badge">--</span></div>
          <div class="kv">
            <div><span data-i18n="kv.v">线速度 v</span><strong id="c2-v">0.00 m/s</strong></div>
            <div><span data-i18n="kv.w">角速度 w</span><strong id="c2-w">0.00 rad/s</strong></div>
            <div><span data-i18n="kv.clr">当前净距</span><strong id="c2-clr">0.000 m</strong></div>
            <div><span data-i18n="kv.minClr">最小净距</span><strong id="c2-min-clr">0.000 m</strong></div>
            <div><span data-i18n="kv.tArr">时长 / 步数</span><strong id="c2-extra">--</strong></div>
            <div><span data-i18n="kv.st">状态</span><strong id="c2-st">IDLE</strong></div>
          </div>
        </div>
      </div>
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
  <footer id="footer-txt">离线单文件生成（零外部 CDN / 零网络请求） · 由 src/benchmark_planners.py 与 src/benchmark_mppi_v3.py 导出</footer>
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
  const DYN_SCENARIOS = (V3 && V3.scenarios) ? V3.scenarios : [];
  const HAS_DYNAMIC = DYN_SCENARIOS.length > 0;
  const REDUCED_MOTION = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  const I18N = {
    zh: {
      pageTitle: "Isaac Sweeper v3 · DWA / 平滑 DWA / GPU-MPPI 交互回放器",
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
      reset: "重置",
      trails: "历史轨迹",
      margin: "安全裕度圈",
      arc: "预测弧",
      mppiFan: "MPPI 采样束",
      smoothPath: "平滑参考路径",
      inflation: "膨胀代价热力图",
      dynMode: "动态行人模式（v3 GPU-MPPI）",
      suiteLegacy: "当前：经典 6 场景对照（Pure Pursuit / DWA / Smoothed + DWA）",
      suiteDyn: "当前：v3 动态行人 8 场景（DWA / Smoothed + DWA / GPU-MPPI，含速度矢量）",
      overlayLegacy: "叠加对比视图（PP 虚线 / DWA 天蓝 / 平滑 DWA 青绿）",
      overlayDyn: "动态叠加视图（DWA 天蓝 / 平滑 DWA 青绿 / GPU-MPPI 紫 + 采样束）",
      splitLeftLegacy: "原始折线 + DWA（对照）",
      splitRightLegacy: "膨胀层平滑路径 + DWA",
      splitLeftDyn: "Smoothed + DWA（静态快照对照）",
      splitRightDyn: "GPU-MPPI（并行采样束 + 恒速外推）",
      kv: { v: "线速度 v", w: "角速度 w", clr: "当前净距", minClr: "最小净距", tArr: "时长 / 步数", ms: "平均耗时", st: "状态" },
      ok: "安全到达",
      col: "碰撞",
      miss: "未到达",
      tblTitle: "汇总与分场景指标对比（点击行可切换场景）",
      gpuTitle: "RTX 5090 GPU 1 实测 MPPI 并行采样与吞吐基准",
      gpuDynSub: "动态行人 8 场景实测对比（DWA vs Smoothed + DWA vs GPU-MPPI）",
      gpuScaleSub: "单环境采样规模缩放（B=1, T=20，CUDA Event 同步计时）",
      gpuBatchSub: "批量多环境压力吞吐（B × K, T=20）",
      footer: "离线单文件生成（零外部 CDN / 零网络请求） · 由 src/benchmark_planners.py 与 src/benchmark_mppi_v3.py 导出",
      frameWord: "帧",
      helpTitle: "键盘快捷键",
      shortcuts: [
        ["播放 / 暂停", "Space"], ["单步前后", "← / →"], ["快进 10 帧", "Shift + ←/→"],
        ["重置回放", "R"], ["切换场景 1-8", "1 - 8"], ["动态行人模式", "G"],
        ["叠加 / 并排视图", "M"], ["历史轨迹", "T"], ["安全裕度圈", "A"],
        ["预测弧", "L"], ["MPPI 采样束", "F"], ["平滑参考路径", "S"],
        ["膨胀热力图", "I"], ["深浅色主题", "D"], ["帮助面板", "? / Esc"]
      ],
      sumHeadersLegacy: ["方案", "到达率", "无碰撞到达率", "均值路径长", "最大曲率（均值/最差）", "最小裕度（最差/均值）", "平滑耗时", "单拍耗时"],
      sumHeadersDyn: ["方案", "成功率(无碰)", "到达率", "碰撞率", "平均到达时间(全部/成功)", "平滑度(rad/s²)", "最小净距(最差/均值)", "单拍耗时(均值/P95)"],
      detHeadersLegacy: ["场景", "原始 DWA（总长 / 曲率 / 裕度）", "平滑 DWA（总长 / 曲率 / 裕度）", "原始 DWA", "平滑 DWA", "平滑耗时", "状态"],
      detHeadersDyn: ["场景", "DWA", "Smoothed + DWA", "GPU-MPPI", "MPPI 时长", "MPPI 最小净距", "MPPI 耗时"],
      scaleHeaders: ["Rollouts (K)", "CUDA Graph(ms)", "Graph P95(ms)", "Graph 吞吐(steps/s)", "轨迹步/s", "Eager(ms)", "CPU NumPy(ms)", "加速比(vs CPU)"],
      batchHeaders: ["并行环境 (B)", "Rollouts (K)", "CUDA Graph(ms)", "P95(ms)", "环境吞吐(steps/s)", "轨迹步吞吐(traj-steps/s)", "Eager(ms)", "峰值显存(MiB)"],
      yes: "到达", no: "未达", hit: "碰撞", zeroHit: "零碰",
      dynNoData: "未内嵌 v3 动态轨迹",
      cardLegendDyn: "恒速/往返行人（箭头表示瞬时速度）"
    },
    en: {
      pageTitle: "Isaac Sweeper v3 · DWA / Smoothed+DWA / GPU-MPPI Replay Viewer",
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
      reset: "Reset",
      trails: "Trails",
      margin: "Safety Margin",
      arc: "Pred Arc",
      mppiFan: "MPPI Rollout Fan",
      smoothPath: "Smoothed Path",
      inflation: "Inflation Heatmap",
      dynMode: "Dynamic Pedestrians (v3 GPU-MPPI)",
      suiteLegacy: "Suite: Classic 6 Scenarios (Pure Pursuit / DWA / Smoothed + DWA)",
      suiteDyn: "Suite: v3 Dynamic 8 Pedestrian Scenarios (DWA / Smoothed + DWA / GPU-MPPI + vel vectors)",
      overlayLegacy: "Overlay View (PP dashed / DWA cyan / Smoothed DWA emerald)",
      overlayDyn: "Dynamic Overlay (DWA cyan / Smoothed DWA emerald / GPU-MPPI violet + fan)",
      splitLeftLegacy: "Raw Polyline + DWA (Baseline)",
      splitRightLegacy: "Inflated Smoothed Path + DWA",
      splitLeftDyn: "Smoothed + DWA (Static Snapshot)",
      splitRightDyn: "GPU-MPPI (Rollout Fan + CV Pred)",
      kv: { v: "Linear v", w: "Angular w", clr: "Clearance", minClr: "Min Clr", tArr: "Time / Steps", ms: "Avg Time", st: "Status" },
      ok: "Safe Goal",
      col: "Collision",
      miss: "Timeout",
      tblTitle: "Summary & Per-Scenario Comparison (click row to jump)",
      gpuTitle: "RTX 5090 GPU 1 Measured MPPI Scaling & Throughput",
      gpuDynSub: "8 Dynamic Pedestrian Scenarios (DWA vs Smoothed + DWA vs GPU-MPPI)",
      gpuScaleSub: "Single-Env Rollout Scaling (B=1, T=20, CUDA Event timing)",
      gpuBatchSub: "Batched Multi-Env Stress Throughput (B × K, T=20)",
      footer: "Self-contained offline HTML (zero external CDN / zero network) · Exported by benchmark_planners.py & benchmark_mppi_v3.py",
      frameWord: "Frame",
      helpTitle: "Keyboard Shortcuts",
      shortcuts: [
        ["Play / Pause", "Space"], ["Step ±1", "← / →"], ["Jump ±10", "Shift + ←/→"],
        ["Reset", "R"], ["Scenario 1-8", "1 - 8"], ["Dynamic Mode", "G"],
        ["Overlay / Split", "M"], ["Trails", "T"], ["Safety Margin", "A"],
        ["Pred Arc", "L"], ["MPPI Fan", "F"], ["Smoothed Path", "S"],
        ["Inflation Layer", "I"], ["Theme", "D"], ["Help", "? / Esc"]
      ],
      sumHeadersLegacy: ["Planner", "Arrival Rate", "Collision-Free", "Mean Path Len", "Max Curvature (avg/worst)", "Min Clr (worst/avg)", "Smooth ms", "Step ms"],
      sumHeadersDyn: ["Planner", "Success (no hit)", "Arrival", "Collision", "Mean Time (all/safe)", "Smoothness (rad/s²)", "Min Clr (worst/avg)", "Step ms (avg/P95)"],
      detHeadersLegacy: ["Scenario", "Raw DWA (len / k / clr)", "Smoothed DWA (len / k / clr)", "Raw DWA", "Smoothed DWA", "Smooth ms", "Status"],
      detHeadersDyn: ["Scenario", "DWA", "Smoothed + DWA", "GPU-MPPI", "MPPI Time", "MPPI Min Clr", "MPPI ms"],
      scaleHeaders: ["Rollouts (K)", "CUDA Graph (ms)", "Graph P95 (ms)", "Graph (steps/s)", "traj-steps/s", "Eager (ms)", "CPU NumPy (ms)", "Speedup (vs CPU)"],
      batchHeaders: ["Envs (B)", "Rollouts (K)", "CUDA Graph (ms)", "P95 (ms)", "Env steps/s", "traj-steps/s", "Eager (ms)", "Peak VRAM (MiB)"],
      yes: "Hit", no: "Miss", hit: "Coll", zeroHit: "Safe",
      dynNoData: "No v3 dynamic traces embedded",
      cardLegendDyn: "Pedestrians (arrows show velocity)"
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
    theme: "dark",
    lastTick: 0,
    accum: 0,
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
    cPrimary: document.getElementById("canvas-primary"),
    cSecondary: document.getElementById("canvas-secondary"),
    btnLang: document.getElementById("btn-lang"),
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
    tglDynMode: document.getElementById("tgl-dynamic-mode"),
    tglTrails: document.getElementById("tgl-trails"),
    tglMargin: document.getElementById("tgl-margin"),
    tglArc: document.getElementById("tgl-arc"),
    tglMppiFan: document.getElementById("tgl-mppi-fan"),
    tglSmoothPath: document.getElementById("tgl-smooth-path"),
    tglInflation: document.getElementById("tgl-inflation"),
    summaryHead: document.getElementById("summary-head"),
    summaryBody: document.getElementById("summary-body"),
    detailHead: document.getElementById("detail-head"),
    detailBody: document.getElementById("detail-body"),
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
  function activeKeys() {
    return (state.dynamicMode && HAS_DYNAMIC)
      ? ["DWA", "Smoothed + DWA", "GPU-MPPI"]
      : ["Pure Pursuit", "DWA", "Smoothed + DWA"];
  }
  function currentScenario() {
    const list = activeScenarios();
    return list[Math.min(state.scenarioIdx, list.length - 1)];
  }
  function maxFrames(sc) {
    return Math.max(...activeKeys().map((k) => sc.runs[k] ? sc.runs[k].frames.length : 0), 1);
  }
  function frameAt(run, idx) {
    return run.frames[Math.min(idx, run.frames.length - 1)];
  }

  function applyTexts() {
    const t = tr();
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
    document.getElementById("lbl-reset").textContent = t.reset;
    document.getElementById("lbl-trails").textContent = t.trails;
    document.getElementById("lbl-margin").textContent = t.margin;
    document.getElementById("lbl-arc").textContent = t.arc;
    document.getElementById("lbl-mppi-fan").textContent = t.mppiFan;
    document.getElementById("lbl-smooth-path").textContent = t.smoothPath;
    document.getElementById("lbl-inflation").textContent = t.inflation;
    document.getElementById("lbl-dyn-mode").textContent = t.dynMode;
    document.getElementById("tbl-card-title").textContent = t.tblTitle;
    document.getElementById("gpu-panel-title").textContent = t.gpuTitle;
    document.getElementById("gpu-dyn-sub").textContent = t.gpuDynSub;
    document.getElementById("gpu-scale-sub").textContent = t.gpuScaleSub;
    document.getElementById("gpu-batch-sub").textContent = t.gpuBatchSub;
    document.getElementById("footer-txt").textContent = t.footer;
    document.getElementById("help-title").textContent = t.helpTitle;
    el.suiteHint.textContent = (state.dynamicMode && HAS_DYNAMIC) ? t.suiteDyn : t.suiteLegacy;
    el.tglDynMode.disabled = !HAS_DYNAMIC;
    el.tglDynMode.setAttribute("aria-pressed", String(state.dynamicMode && HAS_DYNAMIC));
    if (!HAS_DYNAMIC) el.suiteHint.textContent += " · (" + t.dynNoData + ")";

    document.querySelectorAll("[data-i18n]").forEach((node) => {
      const path = node.getAttribute("data-i18n").split(".");
      let cur = t;
      for (const p of path) cur = cur && cur[p];
      if (typeof cur === "string") node.textContent = cur;
    });

    el.shortcutList.textContent = "";
    t.shortcuts.forEach(([label, key]) => {
      const row = document.createElement("div");
      const s = document.createElement("span"); s.textContent = label;
      const k = document.createElement("span"); k.className = "kbd"; k.textContent = key;
      row.appendChild(s); row.appendChild(k);
      el.shortcutList.appendChild(row);
    });

    updateStageHeaders();
    buildTablesAndNav();
    buildGpuPanel();
  }

  function updateStageHeaders() {
    const t = tr();
    const dyn = state.dynamicMode && HAS_DYNAMIC;
    if (state.split) {
      el.stageLabelPrimary.textContent = dyn ? t.splitLeftDyn : t.splitLeftLegacy;
      el.stageLabelSecondary.textContent = dyn ? t.splitRightDyn : t.splitRightLegacy;
    } else {
      el.stageLabelPrimary.textContent = dyn ? t.overlayDyn : t.overlayLegacy;
    }
    const items = dyn
      ? [["dot-dwa", "DWA"], ["dot-smdwa", "Smoothed + DWA"], ["dot-mppi", "GPU-MPPI"], ["dot-col", t.cardLegendDyn]]
      : [["dot-pp", "Pure Pursuit"], ["dot-dwa", "DWA"], ["dot-smdwa", "Smoothed + DWA"], ["dot-col", t.col]];
    el.legendPrimary.textContent = "";
    items.forEach(([cls, label]) => {
      const sp = document.createElement("span");
      const dot = document.createElement("i"); dot.className = "dot " + cls;
      sp.appendChild(dot); sp.appendChild(document.createTextNode(label));
      el.legendPrimary.appendChild(sp);
    });
    el.legendSecondary.textContent = "";
    const secDot = document.createElement("span");
    const sd = document.createElement("i"); sd.className = "dot " + (dyn ? "dot-mppi" : "dot-smdwa");
    secDot.appendChild(sd); secDot.appendChild(document.createTextNode(dyn ? "GPU-MPPI + Rollout Fan" : "Smoothed + DWA"));
    el.legendSecondary.appendChild(secDot);
  }

  function applyTheme() {
    document.documentElement.setAttribute("data-theme", state.theme);
    const isLight = state.theme === "light";
    el.btnTheme.setAttribute("aria-pressed", String(isLight));
    document.getElementById("lbl-theme").textContent = isLight ? tr().themeDark : tr().themeLight;
    try { localStorage.setItem("dwa_viewer_theme", state.theme); } catch (_err) {}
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

  function drawSceneOnCanvas(canvas, keys) {
    const sc = currentScenario();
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
    ctx.globalAlpha = 0.50;
    ctx.setLineDash([5, 5]);
    ctx.lineWidth = 1.6;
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

    // 障碍物与动态行人（优先从 GPU-MPPI 或第一个可用 run 读取带速度的瞬时状态）
    const refRun = sc.runs["GPU-MPPI"] || sc.runs[keys[0]] || sc.runs["DWA"];
    const refFrame = frameAt(refRun, state.frame);
    (refFrame.obs || []).forEach((ob) => {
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
        ctx.globalAlpha = 0.28;
        ctx.beginPath(); ctx.arc(cx, cy, rPx, 0, Math.PI * 2); ctx.fill();
        ctx.globalAlpha = 0.95;
        ctx.strokeStyle = cssVar("--danger"); ctx.lineWidth = 2; ctx.stroke();
        // 动态速度矢量箭头（恒速 / 往返行人）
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

    // MPPI 并行采样束（优先画在机器人与轨迹底层，避免遮挡车体）
    if (state.showMppiFan && keys.includes("GPU-MPPI") && sc.runs["GPU-MPPI"]) {
      const mf = frameAt(sc.runs["GPU-MPPI"], state.frame);
      if (mf.fan && mf.fan.length > 0) {
        mf.fan.forEach((trj) => {
          if (!trj.pts || trj.pts.length < 2) return;
          ctx.save();
          if (trj.safe) {
            ctx.strokeStyle = cssVar("--mppi");
            ctx.globalAlpha = 0.14 + 0.52 * trj.w;
            ctx.lineWidth = 1.0 + 1.8 * trj.w;
          } else {
            ctx.strokeStyle = cssVar("--danger");
            ctx.globalAlpha = 0.16;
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

    const colorMap = {
      "Pure Pursuit": [cssVar("--pp"), true],
      "DWA": [cssVar("--dwa"), false],
      "Smoothed + DWA": [cssVar("--smdwa"), false],
      "GPU-MPPI": [cssVar("--mppi"), false],
    };

    keys.forEach((runName) => {
      const run = sc.runs[runName];
      if (!run) return;
      const [color, dashed] = colorMap[runName] || [cssVar("--dwa"), false];
      const f = frameAt(run, state.frame);
      if (state.showTrails) {
        ctx.save();
        ctx.strokeStyle = color;
        ctx.lineWidth = dashed ? 2.3 : 3.0;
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
      if (state.showArc && f.arc && f.arc.length > 1) {
        ctx.save();
        ctx.strokeStyle = color;
        ctx.globalAlpha = 0.65;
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
        ctx.lineWidth = f.clr <= 0 ? 2.5 : 1.4;
        ctx.setLineDash([4, 4]);
        ctx.beginPath();
        ctx.arc(rx, ry, (META.robot_radius + META.safety_margin) * map.scale, 0, Math.PI * 2);
        ctx.stroke();
        ctx.restore();
      }
      ctx.save();
      ctx.fillStyle = f.clr <= 0 ? cssVar("--danger") : color;
      ctx.strokeStyle = "#ffffff"; ctx.lineWidth = 1.6;
      ctx.beginPath(); ctx.arc(rx, ry, rr, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(rx, ry);
      ctx.lineTo(rx + Math.cos(f.p[2]) * rr * 1.15, ry - Math.sin(f.p[2]) * rr * 1.15);
      ctx.strokeStyle = "#ffffff"; ctx.lineWidth = 2.1; ctx.stroke();
      ctx.restore();
    });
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
      if (!run) return;
      const f = frameAt(run, state.frame);
      document.getElementById("card" + idx + "-title").textContent = key;
      const badge = document.getElementById("c" + idx + "-badge");
      badge.textContent = run.collided ? t.col : (run.reached ? t.ok : t.miss);
      badge.className = "badge " + (run.collided ? "badge-danger" : (run.reached ? "badge-ok" : "badge-warn"));
      document.getElementById("c" + idx + "-v").textContent = f.v.toFixed(2) + " m/s";
      document.getElementById("c" + idx + "-w").textContent = f.w.toFixed(2) + " rad/s";
      document.getElementById("c" + idx + "-clr").textContent = f.clr.toFixed(3) + " m";
      document.getElementById("c" + idx + "-min-clr").textContent = run.min_clearance_m.toFixed(3) + " m";
      document.getElementById("c" + idx + "-extra").textContent = run.sim_time_s.toFixed(1) + "s / " + run.steps;
      if (idx === 0) {
        document.getElementById("c0-ms").textContent = run.avg_time_ms.toFixed(3) + " ms";
      } else {
        document.getElementById("c" + idx + "-st").textContent = f.st;
      }
    });
  }

  function renderTickMarks() {
    const sc = currentScenario();
    const total = Math.max(1, maxFrames(sc) - 1);
    el.tickMarks.textContent = "";
    const checkRun = sc.runs["GPU-MPPI"] || sc.runs["Smoothed + DWA"] || sc.runs["DWA"];
    if (!checkRun) return;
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

  function draw() {
    const dyn = state.dynamicMode && HAS_DYNAMIC;
    if (state.split) {
      drawSceneOnCanvas(el.cPrimary, dyn ? ["Smoothed + DWA"] : ["DWA"]);
      drawSceneOnCanvas(el.cSecondary, dyn ? ["GPU-MPPI"] : ["Smoothed + DWA"]);
    } else {
      drawSceneOnCanvas(el.cPrimary, activeKeys());
    }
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
    if (dyn && V3 && V3.report && V3.report.summaries) {
      setHeaderRow(el.summaryHead, t.sumHeadersDyn);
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
      setHeaderRow(el.detailHead, t.detHeadersDyn);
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

    setHeaderRow(el.gpuDynHead, t.sumHeadersDyn);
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
    announce(state.dynamicMode ? tr().suiteDyn : tr().suiteLegacy);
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

  document.addEventListener("keydown", (ev) => {
    const tag = (ev.target && ev.target.tagName) || "";
    if (tag === "INPUT" || tag === "SELECT" || tag === "TEXTAREA") return;
    if (ev.key === "Escape") { if (el.modal.classList.contains("open")) { ev.preventDefault(); closeHelp(); } return; }
    if (ev.key === " ") { ev.preventDefault(); setPlaying(!state.playing); }
    else if (ev.key === "ArrowLeft") { ev.preventDefault(); stepFrame(ev.shiftKey ? -10 : -1); }
    else if (ev.key === "ArrowRight") { ev.preventDefault(); stepFrame(ev.shiftKey ? 10 : 1); }
    else if (ev.key === "r" || ev.key === "R") { state.frame = 0; setPlaying(false); draw(); }
    else if (ev.key === "g" || ev.key === "G") { toggleDynamicSuite(); }
    else if (ev.key === "m" || ev.key === "M") { toggleSplit(); }
    else if (ev.key === "t" || ev.key === "T") { el.tglTrails.click(); }
    else if (ev.key === "a" || ev.key === "A") { el.tglMargin.click(); }
    else if (ev.key === "l" || ev.key === "L") { el.tglArc.click(); }
    else if (ev.key === "f" || ev.key === "F") { el.tglMppiFan.click(); }
    else if (ev.key === "s" || ev.key === "S") { el.tglSmoothPath.click(); }
    else if (ev.key === "i" || ev.key === "I") { el.tglInflation.click(); }
    else if (ev.key === "d" || ev.key === "D") { el.btnTheme.click(); }
    else if (ev.key === "e" || ev.key === "E") { el.btnLang.click(); }
    else if (ev.key === "?" || ev.key === "h" || ev.key === "H") {
      if (el.modal.classList.contains("open")) closeHelp(); else openHelp();
    } else if (/^[1-9]$/.test(ev.key)) {
      const idx = parseInt(ev.key, 10) - 1;
      if (idx < activeScenarios().length) selectScenario(idx);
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
        if (state.frame >= total) setPlaying(false);
      }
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


def export_html_viewer(
    payload: dict[str, Any],
    output_path: str | pathlib.Path,
    *,
    v3_report: dict[str, Any] | None = None,
    v3_traces: dict[str, Any] | None = None,
) -> pathlib.Path:
    """将经典基准与可选 v3 动态/GPU-MPPI 实测数据注入零外链模板，导出离线单文件 HTML。"""
    merged = dict(payload)
    if v3_report is not None or v3_traces is not None:
        merged["v3"] = {
            "report": v3_report,
            "scenarios": (v3_traces or {}).get("scenarios", []),
        }
    safe_json = json.dumps(merged, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    html = _HTML_TEMPLATE.replace("__BENCH_PAYLOAD__", safe_json)
    out = pathlib.Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    return out
