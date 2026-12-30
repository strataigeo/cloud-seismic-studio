import os
import json
import base64
from io import BytesIO
from typing import List, Dict
import numpy as np
from scipy.interpolate import griddata
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

app = FastAPI(title="Cloud Seismic & Live Mapping Studio")

# ==========================================
# 1. 云端持久化数据存储初始化
# ==========================================
DATA_DIR = "workspace_data"
os.makedirs(DATA_DIR, exist_ok=True)
STATE_FILE = os.path.join(DATA_DIR, "project_state.json")

# 生成仿真 3D 地震工区 (60 Inline x 60 Crossline x 150 Time)
def init_synthetic_cube():
    il = np.arange(60)
    xl = np.arange(60)
    t = np.arange(150)
    IL, XL, T = np.meshgrid(il, xl, t, indexing='ij')
    # 构造一个带倾角的背斜模型作为目标层位 T0
    horizon_t0 = 60 + 25 * np.exp(-((IL - 30)**2 + (XL - 30)**2) / 350.0) - 0.15 * IL
    # 生成合成地震子波剖面
    freq = 0.08
    seismic = np.cos(2 * np.pi * freq * (T - horizon_t0)) * np.exp(-0.02 * (T - horizon_t0)**2)
    seismic += 0.15 * np.random.RandomState(42).normal(size=seismic.shape)
    return seismic, horizon_t0

SEISMIC_CUBE, TRUE_HORIZON = init_synthetic_cube()

# 初始化或加载已保存的解释工程状态
def load_state():
    if os.path.exists(STATE_FILE):
        with open(STATE_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    # 默认提供3口井的初始控制点，用于冷启动成图
    initial_state = {
        "project_name": "Demo_Basin_Block_A",
        "horizon_name": "T2_Top_Reservoir",
        "wells": [
            {"name": "Well-1", "il": 15, "xl": 15, "twt": float(TRUE_HORIZON[15, 15])},
            {"name": "Well-2", "il": 30, "xl": 30, "twt": float(TRUE_HORIZON[30, 30])},
            {"name": "Well-3", "il": 45, "xl": 45, "twt": float(TRUE_HORIZON[45, 45])}
        ],
        "picks": [
            {"il": 15, "xl": 15, "twt": float(TRUE_HORIZON[15, 15]), "author": "Well_Calib"},
            {"il": 30, "xl": 30, "twt": float(TRUE_HORIZON[30, 30]), "author": "Well_Calib"},
            {"il": 45, "xl": 45, "twt": float(TRUE_HORIZON[45, 45]), "author": "Well_Calib"}
        ]
    }
    save_state(initial_state)
    return initial_state

def save_state(state):
    with open(STATE_FILE, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2, ensure_ascii=False)

PROJECT_STATE = load_state()

# ==========================================
# 2. 核心地学成图引擎 (剖面渲染 + 动态构造图)
# ==========================================
def render_seismic_slice(inline_idx: int) -> str:
    section = SEISMIC_CUBE[inline_idx, :, :].T  # shape: (150, 60)
    fig, ax = plt.subplots(figsize=(6, 4.5), dpi=130)
    ax.imshow(section, cmap="RdBu_r", aspect="auto", vmin=-1.0, vmax=1.0)
    
    # 叠加当前 Inline 上的井位与已拾取控制点
    for w in PROJECT_STATE["wells"]:
        if abs(w["il"] - inline_idx) <= 1:
            ax.axvline(w["xl"], color="#00ff88", linestyle="--", linewidth=1.2)
            ax.plot(w["xl"], w["twt"], marker="o", color="#00ff88", markersize=6)
            ax.text(w["xl"] + 0.8, w["twt"] - 3, w["name"], color="#00ff88", fontsize=8, fontweight="bold")
            
    line_picks = sorted([p for p in PROJECT_STATE["picks"] if p["il"] == inline_idx], key=lambda k: k["xl"])
    if line_picks:
        xls = [p["xl"] for p in line_picks]
        twts = [p["twt"] for p in line_picks]
        ax.plot(xls, twts, color="#ffcc00", marker=".", linewidth=1.8, markersize=5, label="Picked Horizon")
        
    ax.set_title(f"Inline {inline_idx} - Seismic Interpretation View", color="white", fontsize=10)
    ax.set_xlabel("Crossline Index", color="#cccccc", fontsize=8)
    ax.set_ylabel("TWT Sample (ms)", color="#cccccc", fontsize=8)
    ax.tick_params(colors="#cccccc", labelsize=7)
    fig.patch.set_facecolor("#1e1e24")
    ax.set_facecolor("#1e1e24")
    
    buf = BytesIO()
    plt.tight_layout()
    plt.savefig(buf, format="png", facecolor=fig.get_facecolor())
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode("utf-8")

def render_live_structure_map(current_inline: int) -> str:
    picks = PROJECT_STATE["picks"]
    grid_il, grid_xl = np.mgrid[0:60:1, 0:60:1]
    
    fig, ax = plt.subplots(figsize=(5.5, 4.5), dpi=130)
    if len(picks) >= 3:
        pts = np.array([[p["il"], p["xl"]] for p in picks])
        vals = np.array([p["twt"] for p in picks])
        # 结合线性与最近邻插值保证全工区外推稳定性
        grid_z = griddata(pts, vals, (grid_il, grid_xl), method="cubic")
        grid_z_near = griddata(pts, vals, (grid_il, grid_xl), method="nearest")
        grid_z = np.where(np.isnan(grid_z), grid_z_near, grid_z)
        
        cf = ax.contourf(grid_xl, grid_il, grid_z, levels=18, cmap="viridis_r")
        cs = ax.contour(grid_xl, grid_il, grid_z, levels=10, colors="black", linewidths=0.6, alpha=0.6)
        ax.clabel(cs, inline=True, fontsize=7, fmt="%.0f")
        cbar = plt.colorbar(cf, ax=ax, shrink=0.82)
        cbar.set_label("T0 Time (ms)", color="#cccccc", fontsize=8)
        cbar.ax.tick_params(colors="#cccccc", labelsize=7)

    # 绘制当前测线位置与控制点分布
    ax.axhline(current_inline, color="#ff4d4d", linestyle="-", linewidth=1.2, label=f"Active Inline {current_inline}")
    ax.scatter([p["xl"] for p in picks], [p["il"] for p in picks], c="#ffcc00", s=12, alpha=0.8, label="Control Picks")
    for w in PROJECT_STATE["wells"]:
        ax.scatter(w["xl"], w["il"], c="#00ff88", marker="^", s=50, edgecolors="black", zorder=5)
        ax.text(w["xl"] + 1, w["il"] + 1, w["name"], color="white", fontsize=8, fontweight="bold")
        
    ax.set_title(f"Live Structure Map ({PROJECT_STATE['horizon_name']})", color="white", fontsize=10)
    ax.set_xlabel("Crossline", color="#cccccc", fontsize=8)
    ax.set_ylabel("Inline", color="#cccccc", fontsize=8)
    ax.legend(loc="lower right", fontsize=7, facecolor="#2b2b36", labelcolor="white")
    ax.tick_params(colors="#cccccc", labelsize=7)
    fig.patch.set_facecolor("#1e1e24")
    ax.set_facecolor("#1e1e24")
    
    buf = BytesIO()
    plt.tight_layout()
    plt.savefig(buf, format="png", facecolor=fig.get_facecolor())
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode("utf-8")

# ==========================================
# 3. API 路由与协同状态接口
# ==========================================
class PickBatch(BaseModel):
    inline: int
    points: List[Dict[str, float]]  # [{"xl": 20, "twt": 75.5}, ...]
    author: str = "iPad_User"

@app.get("/api/view/{inline_idx}")
def get_workspace_view(inline_idx: int):
    inline_idx = max(0, min(59, inline_idx))
    return {
        "inline": inline_idx,
        "total_picks": len(PROJECT_STATE["picks"]),
        "seismic_img": render_seismic_slice(inline_idx),
        "map_img": render_live_structure_map(inline_idx)
    }

@app.post("/api/picks")
def add_pencil_picks(batch: PickBatch):
    # 更新当前 Inline 上的新拾取点（覆盖邻近道号实现实时修正）
    new_xls = {int(round(pt["xl"])) for pt in batch.points}
    PROJECT_STATE["picks"] = [
        p for p in PROJECT_STATE["picks"]
        if not (p["il"] == batch.inline and int(round(p["xl"])) in new_xls)
    ]
    for pt in batch.points:
        xl_int = max(0, min(59, int(round(pt["xl"]))))
        twt_val = max(0.0, min(149.0, float(pt["twt"])))
        PROJECT_STATE["picks"].append({
            "il": batch.inline,
            "xl": xl_int,
            "twt": twt_val,
            "author": batch.author
        })
    save_state(PROJECT_STATE)
    return get_workspace_view(batch.inline)

@app.post("/api/reset")
def reset_workspace():
    if os.path.exists(STATE_FILE):
        os.remove(STATE_FILE)
    global PROJECT_STATE
    PROJECT_STATE = load_state()
    return get_workspace_view(30)

# ==========================================
# 4. iPad 桌面级多窗口交互前端 (支持 Apple Pencil 防误触)
# ==========================================
@app.get("/", response_class=HTMLResponse)
def index():
    return """
<!DOCTYPE html>
<html lang="zh">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0, maximum-scale=1.0, user-scalable=no">
<meta name="apple-mobile-web-app-capable" content="yes">
<meta name="apple-mobile-web-app-status-bar-style" content="black-translucent">
<title>CloudSeis Studio</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }
  body { background: #141418; color: #e0e0e0; height: 100vh; display: flex; flex-direction: column; overflow: hidden; }
  /* 顶部专业软件工具栏 */
  .toolbar { height: 48px; background: #23232c; border-bottom: 1px solid #383846; display: flex; align-items: center; padding: 0 16px; gap: 14px; }
  .brand { font-weight: 700; color: #4da6ff; font-size: 15px; margin-right: 10px; }
  .btn { background: #32323e; color: #fff; border: 1px solid #4a4a5a; padding: 5px 12px; border-radius: 5px; font-size: 13px; cursor: pointer; }
  .btn:active { background: #4da6ff; }
  .btn-warn { border-color: #d9534f; color: #ff8080; }
  .status-badge { margin-left: auto; font-size: 12px; background: #1a2e22; color: #00ff88; padding: 4px 10px; border-radius: 12px; border: 1px solid #00aa55; }
  /* 主工作区三栏停靠布局 */
  .workspace { flex: 1; display: flex; overflow: hidden; }
  .sidebar { width: 220px; background: #1b1b22; border-right: 1px solid #32323e; padding: 12px; display: flex; flex-direction: column; gap: 14px; font-size: 13px; }
  .panel-title { font-size: 11px; text-transform: uppercase; color: #888899; letter-spacing: 0.8px; margin-bottom: 6px; font-weight: 600; }
  .tree-item { padding: 5px 8px; background: #252530; border-radius: 4px; margin-bottom: 4px; }
  .main-views { flex: 1; display: flex; padding: 10px; gap: 10px; overflow: hidden; }
  .window-card { flex: 1; background: #1e1e24; border: 1px solid #353542; border-radius: 6px; display: flex; flex-direction: column; overflow: hidden; }
