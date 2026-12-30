import os
from typing import List, Dict
import requests
import numpy as np
import pandas as pd
from fastapi import FastAPI, UploadFile, File
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel
import geo_engine as ge

app = FastAPI(title="CloudSeis Hybrid Studio")
PROJECT_STATE = ge.load_state()

class ColabConnectReq(BaseModel):
    url: str

@app.post("/api/connect_colab")
def connect_colab(req: ColabConnectReq):
    clean_url = req.url.rstrip("/")
    try:
        r = requests.get(f"{clean_url}/colab/meta", timeout=8)
        meta = r.json()
        ge.REMOTE_META["connected"] = True
        ge.REMOTE_META["url"] = clean_url
        ge.REMOTE_META["shape"] = meta["shape"]
        PROJECT_STATE["colab_url"] = clean_url
        ge.SLICE_CACHE.clear()
        ge.save_state(PROJECT_STATE)
        return {"status": "ok", "n_il": meta["n_il"], "message": f"成功连接 Colab F3 节点！维度: {meta['shape']}"}
    except Exception as e:
        return {"status": "error", "message": f"连接失败: {e}"}

class GpuTrackReq(BaseModel):
    inline: int

@app.post("/api/gpu_track")
def trigger_gpu_track(req: GpuTrackReq):
    if not ge.REMOTE_META["connected"]:
        return {"status": "error", "message": "请先绑定 Colab 链接！"}
    line_seeds = [p for p in PROJECT_STATE["picks"] if p["il"] == req.inline]
    if not line_seeds:
        return {"status": "error", "message": "请先用 Pencil 在当前剖面划出控制点！"}
    try:
        r = requests.post(f"{ge.REMOTE_META['url']}/colab/gpu_track", json={"control_picks": line_seeds}, timeout=15)
        new_picks = r.json().get("new_picks", [])
        existing = {(p["il"], p["xl"]): p["twt"] for p in PROJECT_STATE["picks"]}
        for npk in new_picks:
            existing[(int(npk["il"]), int(npk["xl"]))] = float(npk["twt"])
        PROJECT_STATE["picks"] = [{"il": k[0], "xl": k[1], "twt": v} for k, v in existing.items()]
        ge.save_state(PROJECT_STATE)
        return {"status": "ok", "added": len(new_picks)}
    except Exception as e:
        return {"status": "error", "message": f"GPU 追踪失败: {e}"}

@app.get("/api/meta")
def get_meta():
    n_il, n_xl, n_t = ge.get_dims()
    return {
        "project_name": "Netherlands F3 (Colab GPU)" if ge.REMOTE_META["connected"] else "Synthetic_Block_A",
        "colab_url": ge.REMOTE_META["url"],
        "n_il": n_il, "n_xl": n_xl, "n_t": n_t,
        "horizon_picks": len(PROJECT_STATE["picks"]),
        "fault_picks": len(PROJECT_STATE["faults"])
    }

@app.get("/api/img/seismic")
def img_seismic(inline: int = 30):
    return Response(content=ge.plot_seismic_png(PROJECT_STATE, inline), media_type="image/png")

@app.get("/api/img/map")
def img_map(inline: int = 30, map_type: str = "structure"):
    return Response(content=ge.plot_map_png(PROJECT_STATE, inline, map_type), media_type="image/png")

class PickBatch(BaseModel):
    inline: int
    mode: str = "horizon"
    fault_id: str = "F1"
    points: List[Dict[str, float]]

@app.post("/api/picks")
def add_picks(batch: PickBatch):
    n_il, n_xl, n_t = ge.get_dims()
    if batch.mode == "horizon":
        new_xls = {int(round(pt["xl"])) for pt in batch.points}
        PROJECT_STATE["picks"] = [
            p for p in PROJECT_STATE["picks"]
            if not (p["il"] == batch.inline and int(round(p["xl"])) in new_xls)
        ]
        for pt in batch.points:
            PROJECT_STATE["picks"].append({
                "il": batch.inline,
                "xl": int(np.clip(round(pt["xl"]), 0, n_xl - 1)),
                "twt": float(np.clip(pt["twt"], 0, n_t - 1))
            })
    else:
        PROJECT_STATE["faults"] = [
            f for f in PROJECT_STATE["faults"]
            if not (f["il"] == batch.inline and f["fault_id"] == batch.fault_id)
        ]
        for pt in batch.points:
            PROJECT_STATE["faults"].append({
                "fault_id": batch.fault_id,
                "il": batch.inline,
                "xl": int(np.clip(round(pt["xl"]), 0, n_xl - 1)),
                "twt": float(np.clip(pt["twt"], 0, n_t - 1))
            })
    ge.save_state(PROJECT_STATE)
    return {"status": "ok"}

@app.post("/api/upload/wells")
async def upload_wells(file: UploadFile = File(...)):
    save_path = os.path.join(ge.DATA_DIR, file.filename)
    with open(save_path, "wb") as f:
        f.write(await file.read())
    df = pd.read_csv(save_path)
    PROJECT_STATE["wells"] = df.to_dict(orient="records")
    for w in PROJECT_STATE["wells"]:
        PROJECT_STATE["picks"].append({"il": int(w["il"]), "xl": int(w["xl"]), "twt": float(w["twt"])})
    ge.save_state(PROJECT_STATE)
    return {"message": f"成功导入 {len(df)} 口井数据！"}

@app.post("/api/reset")
def reset_workspace():
    global PROJECT_STATE
    if os.path.exists(ge.STATE_FILE):
        os.remove(ge.STATE_FILE)
    PROJECT_STATE = ge.load_state()
    return {"status": "reset"}

@app.get("/")
def index():
    return FileResponse("index.html")
@app.get("/app.js")
def get_js():
    return FileResponse("app.js", media_type="application/javascript")

@app.get("/")
def index():
    return FileResponse("index.html")
