let currentInline = 30, maxInline = 59, maxCrossline = 59, maxTime = 149;
let pickMode = 'horizon', mapType = 'structure', isDrawing = false;
let strokePoints = [];
const canvas = document.getElementById('pickOverlay');
const ctx = canvas.getContext('2d');
const imgEl = document.getElementById('seismicImg');

function resizeCanvas() {
  const rect = document.getElementById('seismicBox').getBoundingClientRect();
  canvas.width = rect.width;
  canvas.height = rect.height;
}
window.addEventListener('resize', resizeCanvas);

function setPickMode(mode) {
  pickMode = mode;
  document.getElementById('modeHorizonBtn').className = mode === 'horizon' ? 'btn active-horizon' : 'btn';
  document.getElementById('modeFaultBtn').className = mode === 'fault' ? 'btn active-fault' : 'btn';
  document.getElementById('modeLabel').innerText = mode === 'horizon' ? '模式: 层位拾取 (黄线)' : '模式: 断层拾取 (红线)';
  document.getElementById('modeLabel').style.color = mode === 'horizon' ? '#ffcc00' : '#ff4d4d';
}

function setMapType(type) {
  mapType = type;
  document.getElementById('mapStructBtn').className = type === 'structure' ? 'btn active-map' : 'btn';
  document.getElementById('mapSandBtn').className = type === 'sandstone' ? 'btn active-map' : 'btn';
  updateMapImage();
}

function updateMapImage() {
  const ts = new Date().getTime();
  document.getElementById('mapImg').src = `/api/img/map?inline=${currentInline}&map_type=${mapType}&t=${ts}`;
}

async function connectColab() {
  const url = document.getElementById('colabUrlInput').value.trim();
  if (!url) return alert("请先粘贴 Colab 生成的 https://...trycloudflare.com 链接！");
  document.getElementById('statusText').innerText = "🔗 正在连接 Colab F3 节点...";
  const res = await fetch('/api/connect_colab', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({ url: url })
  });
  const data = await res.json();
  alert(data.message);
  if (data.status === "ok") loadView(Math.floor(data.n_il / 2));
}

async function runGpuTrack() {
  document.getElementById('statusText').innerText = "🤖 Colab GPU 正在执行控制点约束追踪...";
  const res = await fetch('/api/gpu_track', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({ inline: currentInline })
  });
  const data = await res.json();
  if (data.status !== "ok") {
    alert(data.message);
  } else {
    document.getElementById('statusText').innerText = `✅ GPU 追踪完成 (+${data.added} 点)`;
    loadView(currentInline);
  }
}

async function loadView(il) {
  currentInline = parseInt(il);
  document.getElementById('ilLabel').innerText = currentInline;
  document.getElementById('ilSlider').value = currentInline;
  document.getElementById('statusText').innerText = "⏳ 加载切片与实时地质图...";
  const ts = new Date().getTime();
  imgEl.src = `/api/img/seismic?inline=${currentInline}&t=${ts}`;
  updateMapImage();

  const res = await fetch('/api/meta');
  const meta = await res.json();
  maxInline = meta.n_il - 1;
  maxCrossline = meta.n_xl - 1;
  maxTime = meta.n_t - 1;
  document.getElementById('ilSlider').max = maxInline;
  document.getElementById('maxIlLabel').innerText = maxInline;
  if (meta.colab_url) document.getElementById('colabUrlInput').value = meta.colab_url;
  document.getElementById('statsInfo').innerHTML = `数据源: <b>${meta.project_name}</b><br>维度: ${meta.n_il}×${meta.n_xl}×${meta.n_t}<br>层位点: ${meta.horizon_picks} | 断层点: ${meta.fault_picks}`;
  document.getElementById('statusText').innerText = "✅ 云端协同已同步";
  resizeCanvas();
  ctx.clearRect(0, 0, canvas.width, canvas.height);
}

function changeInline(delta) {
  let next = Math.max(0, Math.min(maxInline, currentInline + delta));
  loadView(next);
}

function refreshAll() { loadView(currentInline); }

async function uploadWells() {
  const input = document.getElementById('wellFile');
  if (!input.files.length) return alert("请先选择 CSV 文件！");
  const formData = new FormData();
  formData.append("file", input.files[0]);
  const res = await fetch('/api/upload/wells', { method: 'POST', body: formData });
  const data = await res.json();
  alert(data.message);
  loadView(currentInline);
}

async function resetProject() {
  if(!confirm("确定清空解释并恢复初始状态吗？")) return;
  await fetch('/api/reset', {method: 'POST'});
  loadView(Math.floor(maxInline / 2));
}

function isValidStylus(e) { return e.pointerType === 'pen' || e.pointerType === 'mouse'; }

function mapToSeismicCoords(clientX, clientY) {
  const rect = canvas.getBoundingClientRect();
  const plotLeft = rect.left + rect.width * 0.13;
  const plotRight = rect.left + rect.width * 0.95;
  const plotTop = rect.top + rect.height * 0.11;
  const plotBottom = rect.top + rect.height * 0.86;
  const normX = Math.max(0, Math.min(1, (clientX - plotLeft) / (plotRight - plotLeft)));
  const normY = Math.max(0, Math.min(1, (clientY - plotTop) / (plotBottom - plotTop)));
  return { xl: normX * maxCrossline, twt: normY * maxTime };
}

canvas.addEventListener('pointerdown', (e) => {
  if (!isValidStylus(e)) return;
  e.preventDefault();
  isDrawing = true;
  strokePoints = [];
  ctx.strokeStyle = pickMode === 'horizon' ? "#00ffff" : "#ff4d4d";
  ctx.lineWidth = 2.5;
  ctx.beginPath();
  const rect = canvas.getBoundingClientRect();
  ctx.moveTo(e.clientX - rect.left, e.clientY - rect.top);
  strokePoints.push(mapToSeismicCoords(e.clientX, e.clientY));
});

canvas.addEventListener('pointermove', (e) => {
  if (!isDrawing || !isValidStylus(e)) return;
  e.preventDefault();
  const rect = canvas.getBoundingClientRect();
  ctx.lineTo(e.clientX - rect.left, e.clientY - rect.top);
  ctx.stroke();
  strokePoints.push(mapToSeismicCoords(e.clientX, e.clientY));
});

canvas.addEventListener('pointerup', async (e) => {
  if (!isDrawing) return;
  isDrawing = false;
  if (strokePoints.length < 2) return;
  document.getElementById('statusText').innerText = "🚀 上传控制点并重绘地质图...";
  await fetch('/api/picks', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({
      inline: currentInline, mode: pickMode,
      fault_id: document.getElementById('faultIdSelect').value,
      points: strokePoints
    })
  });
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  loadView(currentInline);
});

loadView(30);
