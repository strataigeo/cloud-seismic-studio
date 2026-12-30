import os
import json
from io import BytesIO
import requests
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.interpolate import griddata

DATA_DIR = "workspace_data"
os.makedirs(DATA_DIR, exist_ok=True)
STATE_FILE = os.path.join(DATA_DIR, "project_state_hybrid.json")

def init_synthetic_cube():
    il, xl, t = np.arange(60), np.arange(60), np.arange(150)
    IL2, XL2 = np.meshgrid(il, xl, indexing='ij')
    fault_throw = np.where(XL2 > 32, 10.0, 0.0)
    horizon_t0 = 58 + 24 * np.exp(-((IL2 - 30)**2 + (XL2 - 28)**2) / 360.0) - 0.12 * IL2 + fault_throw
    sand_true = 18.0 * np.exp(-((XL2 - (15 + 0.5 * IL2))**2) / 90.0) + np.where(XL2 > 32, 4.0, 0.0) + 2.0
    IL, XL, T = np.meshgrid(il, xl, t, indexing='ij')
    amp_scale = 0.6 + 0.04 * sand_true[:, :, None]
    seismic = amp_scale * np.cos(2 * np.pi * 0.08 * (T - horizon_t0[:, :, None])) * np.exp(-0.02 * (T - horizon_t0[:, :, None])**2)
    seismic += 0.12 * np.random.RandomState(42).normal(size=seismic.shape)
    return seismic, horizon_t0, sand_true

LOCAL_CUBE, TRUE_HORIZON, TRUE_SAND = init_synthetic_cube()
REMOTE_META = {"connected": False, "url": "", "shape": list(LOCAL_CUBE.shape)}
SLICE_CACHE = {}

def load_state():
    if os.path.exists(STATE_FILE):
        with open(STATE_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    initial_state = {
        "colab_url": "",
        "wells": [
            {"name": "W-1", "il": 15, "xl": 20, "twt": float(TRUE_HORIZON[15, 20]), "sand": float(TRUE_SAND[15, 20])},
            {"name": "W-2", "il": 30, "xl": 28, "twt": float(TRUE_HORIZON[30, 28]), "sand": float(TRUE_SAND[30, 28])},
            {"name": "W-3", "il": 45, "xl": 38, "twt": float(TRUE_HORIZON[45, 38]), "sand": float(TRUE_SAND[45, 38])}
        ],
        "picks": [
            {"il": 15, "xl": 20, "twt": float(TRUE_HORIZON[15, 20])},
            {"il": 30, "xl": 28, "twt": float(TRUE_HORIZON[30, 28])},
            {"il": 45, "xl": 38, "twt": float(TRUE_HORIZON[45, 38])}
        ],
        "faults": []
    }
    save_state(initial_state)
    return initial_state

def save_state(state):
    with open(STATE_FILE, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2, ensure_ascii=False)

def get_dims():
    if REMOTE_META["connected"]:
        return REMOTE_META["shape"]
    return list(LOCAL_CUBE.shape)

def get_seismic_slice(inline_idx: int) -> np.ndarray:
    if REMOTE_META["connected"] and REMOTE_META["url"]:
        cache_key = f"{REMOTE_META['url']}_{inline_idx}"
        if cache_key in SLICE_CACHE:
            return SLICE_CACHE[cache_key]
        try:
            r = requests.get(f"{REMOTE_META['url']}/colab/slice/{inline_idx}", timeout=8)
            if r.status_code == 200:
                arr = np.load(BytesIO(r.content))
                if len(SLICE_CACHE) > 30:
                    SLICE_CACHE.clear()
                SLICE_CACHE[cache_key] = arr
                return arr
        except Exception:
            pass
    idx = int(np.clip(inline_idx, 0, LOCAL_CUBE.shape[0] - 1))
    return LOCAL_CUBE[idx, :, :]

def plot_seismic_png(state: dict, inline: int) -> bytes:
    n_il, n_xl, n_t = get_dims()
    inline = int(np.clip(inline, 0, n_il - 1))
    section = get_seismic_slice(inline).T
    vmax = np.percentile(np.abs(section), 98) + 1e-6

    fig, ax = plt.subplots(figsize=(5.5, 4.2), dpi=100)
    ax.imshow(section, cmap="RdBu_r", aspect="auto", vmin=-vmax, vmax=vmax)

    for w in state["wells"]:
        if abs(w["il"] - inline) <= 1:
            ax.axvline(w["xl"], color="#00ff88", linestyle="--", linewidth=1.1)
            ax.plot(w["xl"], w["twt"], marker="o", color="#00ff88", markersize=5)
            ax.text(w["xl"] + 0.6, w["twt"] - 2, w["name"], color="#00ff88", fontsize=7.5, fontweight="bold")

    line_picks = sorted([p for p in state["picks"] if p["il"] == inline], key=lambda k: k["xl"])
    if line_picks:
        ax.plot([p["xl"] for p in line_picks], [p["twt"] for p in line_picks], color="#ffcc00", marker=".", linewidth=1.8, markersize=4)

    for fid in ["F1", "F2"]:
        f_pts = sorted([f for f in state["faults"] if f["il"] == inline and f["fault_id"] == fid], key=lambda k: k["twt"])
        if f_pts:
            ax.plot([p["xl"] for p in f_pts], [p["twt"] for p in f_pts], color="#ff3333", marker="s", linewidth=2.2, markersize=4)

    ax.set_title(f"Inline {inline} | Horizon (Yellow) & Faults (Red)", color="white", fontsize=9.5)
    ax.set_xlabel("Crossline", color="#cccccc", fontsize=8)
    ax.set_ylabel("Time Sample", color="#cccccc", fontsize=8)
    ax.tick_params(colors="#cccccc", labelsize=7)
    fig.patch.set_facecolor("#1e1e24")
    ax.set_facecolor("#1e1e24")

    buf = BytesIO()
    plt.tight_layout()
    plt.savefig(buf, format="png", facecolor=fig.get_facecolor())
    plt.close(fig)
    return buf.getvalue()

def plot_map_png(state: dict, inline: int, map_type: str) -> bytes:
    n_il, n_xl, n_t = get_dims()
    step_il = max(1, n_il // 80)
    step_xl = max(1, n_xl // 80)
    grid_il, grid_xl = np.mgrid[0:n_il:step_il, 0:n_xl:step_xl]

    picks = state["picks"]
    if len(picks) >= 3:
        pts = np.array([[p["il"], p["xl"]] for p in picks])
        vals = np.array([p["twt"] for p in picks])
        grid_t0 = griddata(pts, vals, (grid_il, grid_xl), method="linear")
        grid_near = griddata(pts, vals, (grid_il, grid_xl), method="nearest")
        grid_t0 = np.where(np.isnan(grid_t0), grid_near, grid_t0)
    else:
        grid_t0 = np.full(grid_il.shape, n_t / 2.0)

    fig, ax = plt.subplots(figsize=(5.2, 4.2), dpi=100)
    if map_type == "structure":
        cf = ax.contourf(grid_xl, grid_il, grid_t0, levels=16, cmap="viridis_r")
        cs = ax.contour(grid_xl, grid_il, grid_t0, levels=8, colors="black", linewidths=0.5, alpha=0.6)
        ax.clabel(cs, inline=True, fontsize=6.5, fmt="%.0f")
        cbar = plt.colorbar(cf, ax=ax, shrink=0.8)
        cbar.set_label("T0 Time / Sample", color="#cccccc", fontsize=8)
        title_str = "Live Fault-Constrained Structure Map"
    else:
        norm_t = (grid_t0 - grid_t0.min()) / (grid_t0.max() - grid_t0.min() + 1e-6)
        grid_sand = 5.0 + 18.0 * (1.0 - norm_t)
        cf = ax.contourf(grid_xl, grid_il, grid_sand, levels=16, cmap="YlOrRd")
        cs = ax.contour(grid_xl, grid_il, grid_sand, levels=8, colors="black", linewidths=0.5, alpha=0.6)
        ax.clabel(cs, inline=True, fontsize=6.5, fmt="%.1f")
        cbar = plt.colorbar(cf, ax=ax, shrink=0.8)
        cbar.set_label("Predicted Sand Thickness (m)", color="#cccccc", fontsize=8)
        title_str = "Live Sandstone Isopach Map"

    cbar.ax.tick_params(colors="#cccccc", labelsize=7)
    ax.axhline(inline, color="#00ffff", linestyle="--", linewidth=1.0, label=f"Inline {inline}")

    for fid in ["F1", "F2"]:
        f_pts = sorted([f for f in state["faults"] if f["fault_id"] == fid], key=lambda k: k["il"])
        if len(f_pts) >= 2:
            ax.plot([p["xl"] for p in f_pts], [p["il"] for p in f_pts], color="#ff2222", linewidth=2.5, label=f"Fault {fid}")

    ax.set_title(title_str, color="white", fontsize=9.5)
    ax.set_xlabel("Crossline", color="#cccccc", fontsize=8)
    ax.set_ylabel("Inline", color="#cccccc", fontsize=8)
    ax.legend(loc="lower right", fontsize=6.5, facecolor="#2b2b36", labelcolor="white")
    ax.tick_params(colors="#cccccc", labelsize=7)
    fig.patch.set_facecolor("#1e1e24")
    ax.set_facecolor("#1e1e24")

    buf = BytesIO()
    plt.tight_layout()
    plt.savefig(buf, format="png", facecolor=fig.get_facecolor())
    plt.close(fig)
    return buf.getvalue()
