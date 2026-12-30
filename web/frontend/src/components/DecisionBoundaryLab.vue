<template>
  <section
    ref="wellRef"
    class="obsidian-well boundary-well"
    aria-label="Live 2D backpropagation and decision boundary lab"
  >
    <div class="well-header boundary-head">
      <div>
        <h2 class="boundary-title">Live 2D Backprop Lab</h2>
        <p class="well-note">
          2 to 8 (Tanh) to 1 (Sigmoid) trained live with MSE and SGD. Click the plot to challenge the boundary with an opposing point.
        </p>
      </div>

      <div class="segmented dark-seg" role="tablist" aria-label="Dataset preset">
        <button
          v-for="preset in PRESETS"
          :key="preset.id"
          type="button"
          role="tab"
          class="segmented-btn"
          :class="{ active: datasetId === preset.id }"
          :aria-selected="datasetId === preset.id"
          @click="selectPreset(preset.id)"
        >
          {{ preset.label }}
        </button>
      </div>
    </div>

    <div class="boundary-stage">
      <div class="plot-col">
        <canvas
          ref="plotCanvasRef"
          class="boundary-canvas"
          width="320"
          height="320"
          aria-label="2D decision boundary heatmap and training points"
          @click="onCanvasClick"
        ></canvas>
      </div>

      <div class="telemetry-col">
        <div class="telemetry-grid">
          <div>
            <div class="tel-label">Epoch</div>
            <div class="tel-val tabular">{{ epoch }}</div>
          </div>
          <div>
            <div class="tel-label">MSE loss</div>
            <div class="tel-val tabular">{{ loss.toFixed(4) }}</div>
          </div>
          <div>
            <div class="tel-label">Accuracy</div>
            <div class="tel-val tabular">{{ correctCount }} / {{ points.length }}</div>
          </div>
        </div>

        <div class="loss-box">
          <div class="loss-head">
            <span class="tel-label">Loss curve</span>
            <span class="tel-label tabular">lr {{ LEARNING_RATE }}</span>
          </div>
          <svg class="loss-svg" viewBox="0 0 220 72" aria-label="MSE loss over epochs">
            <line x1="0" y1="68" x2="220" y2="68" stroke="#2D3038" stroke-width="1" />
            <line x1="0" y1="36" x2="220" y2="36" stroke="#23262D" stroke-width="1" stroke-dasharray="3 3" />
            <polyline
              v-if="lossPolyline"
              :points="lossPolyline"
              fill="none"
              stroke="#60A5FA"
              stroke-width="2"
              stroke-linejoin="round"
              stroke-linecap="round"
            />
          </svg>
        </div>

        <div class="legend-line">
          <span class="legend-item"><span class="dot dot-one"></span>Class 1 (y = 1)</span>
          <span class="legend-item"><span class="dot dot-zero"></span>Class 0 (y = 0)</span>
          <span class="legend-item"><span class="contour-key"></span>y = 0.5</span>
          <span v-if="customCount > 0" class="legend-item"><span class="dot dot-custom"></span>{{ customCount }} added</span>
        </div>
      </div>
    </div>

    <div class="boundary-controls">
      <div class="btn-row">
        <button type="button" class="btn btn-primary" @click="toggleTrain">
          {{ isTraining ? "Pause" : converged ? "Retrain" : "Train" }}
        </button>
        <button type="button" class="btn" :disabled="isTraining" @click="stepEpochs(10)">
          +10 epochs
        </button>
        <button type="button" class="btn" @click="resetAll">
          Reset
        </button>
      </div>
      <span class="well-note tabular">
        {{ converged ? "Converged (idle)" : isTraining ? "Training..." : "Paused" }}
      </span>
    </div>
  </section>
</template>

<script setup>
import { computed, onBeforeUnmount, onMounted, ref } from "vue";

const PRESETS = [
  { id: "xor", label: "XOR" },
  { id: "circle", label: "Circle" },
  { id: "linear", label: "Linear" },
];

const HIDDEN_SIZE = 8;
const LEARNING_RATE = 0.85;
const BASE_MAX_EPOCHS = 1400;
const EPOCHS_PER_FRAME = 6;
const GRID_RES = 40;

const wellRef = ref(null);
const plotCanvasRef = ref(null);

const datasetId = ref("xor");
const points = ref([]);
const epoch = ref(0);
const maxEpochs = ref(BASE_MAX_EPOCHS);
const loss = ref(0.25);
const correctCount = ref(0);
const lossHistory = ref([]);
const isTraining = ref(false);
const converged = ref(false);

const customCount = computed(() => points.value.filter((p) => p.custom).length);

let rafId = null;
let observer = null;
let isVisible = true;
let reducedMotion = false;

// Pure 2 -> 6 (Tanh) -> 1 (Sigmoid) MLP matching src/neural_network_scratch/layers.py
let W1 = [];
let b1 = [];
let W2 = [];
let b2 = 0;

function seededRand(seed) {
  let s = seed >>> 0;
  return () => {
    s = (1664525 * s + 1013904223) >>> 0;
    return s / 4294967296;
  };
}

function makePresetPoints(id) {
  const rand = seededRand(id === "xor" ? 1337 : id === "circle" ? 4242 : 9001);
  const pts = [];

  if (id === "xor") {
    const centers = [
      [-0.56, -0.56, 0],
      [0.56, 0.56, 0],
      [-0.56, 0.56, 1],
      [0.56, -0.56, 1],
    ];
    for (const [cx, cy, y] of centers) {
      for (let k = 0; k < 6; k++) {
        const angle = (k / 6) * Math.PI * 2 + rand() * 0.4;
        const radius = 0.08 + rand() * 0.18;
        pts.push({
          x: cx + Math.cos(angle) * radius,
          y: cy + Math.sin(angle) * radius,
          label: y,
        });
      }
    }
  } else if (id === "circle") {
    for (let i = 0; i < 12; i++) {
      const a = (i / 12) * Math.PI * 2 + rand() * 0.2;
      const r = 0.12 + rand() * 0.24;
      pts.push({ x: Math.cos(a) * r, y: Math.sin(a) * r, label: 1 });
    }
    for (let i = 0; i < 18; i++) {
      const a = (i / 18) * Math.PI * 2 + rand() * 0.2;
      const r = 0.66 + rand() * 0.2;
      pts.push({ x: Math.cos(a) * r, y: Math.sin(a) * r, label: 0 });
    }
  } else {
    for (let i = 0; i < 24; i++) {
      const x = -0.82 + rand() * 1.64;
      const y = -0.82 + rand() * 1.64;
      if (Math.abs(x + y) < 0.18) {
        pts.push({ x: x + 0.22, y: y + 0.22, label: 1 });
      } else {
        pts.push({ x, y, label: x + y > 0 ? 1 : 0 });
      }
    }
  }
  return pts;
}

function initWeights() {
  // Xavier-scaled initialization for crisp, reproducible convergence
  const rand = seededRand(Date.now() ^ (epoch.value + 7919));
  const scale1 = Math.sqrt(2 / (2 + HIDDEN_SIZE)) * 1.6;
  const scale2 = Math.sqrt(2 / (HIDDEN_SIZE + 1)) * 1.4;

  W1 = Array.from({ length: HIDDEN_SIZE }, () => [
    (rand() * 2 - 1) * scale1,
    (rand() * 2 - 1) * scale1,
  ]);
  b1 = Array.from({ length: HIDDEN_SIZE }, () => (rand() * 2 - 1) * 0.25);
  W2 = Array.from({ length: HIDDEN_SIZE }, () => (rand() * 2 - 1) * scale2);
  b2 = 0;
}

function sigmoid(z) {
  if (z >= 0) {
    const ez = Math.exp(-z);
    return 1 / (1 + ez);
  }
  const ez = Math.exp(z);
  return ez / (1 + ez);
}

function forwardSingle(x1, x2) {
  const h = new Array(HIDDEN_SIZE);
  let z2 = b2;
  for (let i = 0; i < HIDDEN_SIZE; i++) {
    const z1 = W1[i][0] * x1 + W1[i][1] * x2 + b1[i];
    const a1 = Math.tanh(z1);
    h[i] = a1;
    z2 += W2[i] * a1;
  }
  return { h, out: sigmoid(z2) };
}

function evaluateMetrics() {
  const pts = points.value;
  if (!pts.length) {
    loss.value = 0;
    correctCount.value = 0;
    return;
  }
  let mse = 0;
  let ok = 0;
  for (let p = 0; p < pts.length; p++) {
    const { out } = forwardSingle(pts[p].x, pts[p].y);
    const diff = pts[p].label - out;
    mse += diff * diff;
    if ((out >= 0.5 ? 1 : 0) === pts[p].label) ok += 1;
  }
  loss.value = mse / pts.length;
  correctCount.value = ok;
}

function trainOneEpoch() {
  const pts = points.value;
  const n = pts.length;
  if (!n) return;

  const dW1 = Array.from({ length: HIDDEN_SIZE }, () => [0, 0]);
  const db1 = new Array(HIDDEN_SIZE).fill(0);
  const dW2 = new Array(HIDDEN_SIZE).fill(0);
  let db2 = 0;

  let mse = 0;
  let ok = 0;

  for (let p = 0; p < n; p++) {
    const { x, y, label } = pts[p];
    const { h, out } = forwardSingle(x, y);
    const err = label - out;
    mse += err * err;
    if ((out >= 0.5 ? 1 : 0) === label) ok += 1;

    // Exact same backprop convention as FullyConnectedLayer (delta = err * f'(z))
    const delta2 = err * out * (1 - out) * 2;
    db2 += delta2;
    for (let i = 0; i < HIDDEN_SIZE; i++) {
      dW2[i] += delta2 * h[i];
      const delta1 = delta2 * W2[i] * (1 - h[i] * h[i]);
      db1[i] += delta1;
      dW1[i][0] += delta1 * x;
      dW1[i][1] += delta1 * y;
    }
  }

  const step = LEARNING_RATE / n;
  b2 += step * db2;
  for (let i = 0; i < HIDDEN_SIZE; i++) {
    W2[i] += step * dW2[i];
    b1[i] += step * db1[i];
    W1[i][0] += step * dW1[i][0];
    W1[i][1] += step * dW1[i][1];
  }

  epoch.value += 1;
  loss.value = mse / n;
  correctCount.value = ok;

  if (epoch.value === 1 || epoch.value % 4 === 0) {
    lossHistory.value.push(loss.value);
  }

  if ((loss.value < 0.004 && ok === n) || epoch.value >= maxEpochs.value) {
    converged.value = true;
    stopLoop();
  }
}

function drawPlot() {
  const cv = plotCanvasRef.value;
  if (!cv) return;
  const ctx = cv.getContext("2d");
  const w = cv.width;
  const h = cv.height;

  // 1. Evaluate 40x40 probability field
  const field = new Float32Array(GRID_RES * GRID_RES);
  const off = document.createElement("canvas");
  off.width = GRID_RES;
  off.height = GRID_RES;
  const octx = off.getContext("2d");
  const img = octx.createImageData(GRID_RES, GRID_RES);

  for (let gy = 0; gy < GRID_RES; gy++) {
    const yCoord = 1 - (gy + 0.5) * (2 / GRID_RES);
    for (let gx = 0; gx < GRID_RES; gx++) {
      const xCoord = -1 + (gx + 0.5) * (2 / GRID_RES);
      const val = forwardSingle(xCoord, yCoord).out;
      field[gy * GRID_RES + gx] = val;

      const idx = (gy * GRID_RES + gx) * 4;
      // Vermilion (#C82829) -> obsidian neutral (#17191E) -> cobalt (#1A4BFF)
      const t = val * 2 - 1; // [-1, 1]
      if (t >= 0) {
        const s = Math.pow(t, 0.85);
        img.data[idx] = Math.round(23 + (34 - 23) * s);
        img.data[idx + 1] = Math.round(25 + (92 - 25) * s);
        img.data[idx + 2] = Math.round(30 + (225 - 30) * s);
      } else {
        const s = Math.pow(-t, 0.85);
        img.data[idx] = Math.round(23 + (185 - 23) * s);
        img.data[idx + 1] = Math.round(25 + (46 - 25) * s);
        img.data[idx + 2] = Math.round(30 + (50 - 30) * s);
      }
      img.data[idx + 3] = 255;
    }
  }
  octx.putImageData(img, 0, 0);

  ctx.imageSmoothingEnabled = true;
  ctx.clearRect(0, 0, w, h);
  ctx.drawImage(off, 0, 0, w, h);

  // 2. Subtle coordinate axes
  ctx.strokeStyle = "rgba(243, 241, 234, 0.14)";
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(w / 2, 0);
  ctx.lineTo(w / 2, h);
  ctx.moveTo(0, h / 2);
  ctx.lineTo(w, h / 2);
  ctx.stroke();

  // 3. Crisp y = 0.5 contour segments (marching-squares edge crossings)
  const cellW = w / GRID_RES;
  const cellH = h / GRID_RES;
  ctx.strokeStyle = "rgba(243, 241, 234, 0.85)";
  ctx.lineWidth = 1.6;
  ctx.beginPath();
  for (let gy = 0; gy < GRID_RES - 1; gy++) {
    for (let gx = 0; gx < GRID_RES - 1; gx++) {
      const v00 = field[gy * GRID_RES + gx] - 0.5;
      const v10 = field[gy * GRID_RES + gx + 1] - 0.5;
      const v01 = field[(gy + 1) * GRID_RES + gx] - 0.5;
      const v11 = field[(gy + 1) * GRID_RES + gx + 1] - 0.5;

      const x0 = (gx + 0.5) * cellW;
      const y0 = (gy + 0.5) * cellH;
      const pts = [];

      if ((v00 < 0) !== (v10 < 0)) pts.push([x0 + (Math.abs(v00) / (Math.abs(v00) + Math.abs(v10))) * cellW, y0]);
      if ((v10 < 0) !== (v11 < 0)) pts.push([x0 + cellW, y0 + (Math.abs(v10) / (Math.abs(v10) + Math.abs(v11))) * cellH]);
      if ((v01 < 0) !== (v11 < 0)) pts.push([x0 + (Math.abs(v01) / (Math.abs(v01) + Math.abs(v11))) * cellW, y0 + cellH]);
      if ((v00 < 0) !== (v01 < 0)) pts.push([x0, y0 + (Math.abs(v00) / (Math.abs(v00) + Math.abs(v01))) * cellH]);

      if (pts.length >= 2) {
        ctx.moveTo(pts[0][0], pts[0][1]);
        ctx.lineTo(pts[1][0], pts[1][1]);
      }
    }
  }
  ctx.stroke();

  // 4. Training data points (user-dropped challenger points get a crisp white outer halo)
  for (const pt of points.value) {
    const px = ((pt.x + 1) / 2) * w;
    const py = ((1 - pt.y) / 2) * h;
    if (pt.custom) {
      ctx.beginPath();
      ctx.arc(px, py, 8.5, 0, Math.PI * 2);
      ctx.strokeStyle = "#F3F1EA";
      ctx.lineWidth = 1.6;
      ctx.stroke();
    }
    ctx.beginPath();
    ctx.arc(px, py, pt.custom ? 5.8 : 5.2, 0, Math.PI * 2);
    ctx.fillStyle = pt.label === 1 ? "#60A5FA" : "#F87171";
    ctx.fill();
    ctx.strokeStyle = "#111215";
    ctx.lineWidth = 2;
    ctx.stroke();
  }
}

const lossPolyline = computed(() => {
  const hist = lossHistory.value;
  if (hist.length < 2) return "";
  const maxVal = Math.max(0.26, hist[0], ...hist);
  const step = Math.max(1, Math.floor(hist.length / 90));
  const sampled = [];
  for (let i = 0; i < hist.length; i += step) sampled.push(hist[i]);
  if (sampled[sampled.length - 1] !== hist[hist.length - 1]) {
    sampled.push(hist[hist.length - 1]);
  }
  return sampled
    .map((v, i) => {
      const x = (i / (sampled.length - 1)) * 220;
      const y = 66 - (Math.min(v, maxVal) / maxVal) * 60;
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(" ");
});

function stopLoop() {
  isTraining.value = false;
  if (rafId !== null) {
    cancelAnimationFrame(rafId);
    rafId = null;
  }
}

function tick() {
  if (!isTraining.value || !isVisible) {
    rafId = null;
    return;
  }
  for (let i = 0; i < EPOCHS_PER_FRAME; i++) {
    if (!isTraining.value) break;
    trainOneEpoch();
  }
  drawPlot();
  if (isTraining.value) {
    rafId = requestAnimationFrame(tick);
  }
}

function startLoop() {
  if (converged.value) {
    resetNetworkOnly();
  }
  isTraining.value = true;
  if (rafId === null && isVisible) {
    rafId = requestAnimationFrame(tick);
  }
}

function toggleTrain() {
  if (isTraining.value) {
    stopLoop();
  } else {
    startLoop();
  }
}

function stepEpochs(count) {
  stopLoop();
  converged.value = false;
  for (let i = 0; i < count; i++) {
    trainOneEpoch();
    if (converged.value) break;
  }
  drawPlot();
}

function resetNetworkOnly() {
  stopLoop();
  epoch.value = 0;
  maxEpochs.value = BASE_MAX_EPOCHS;
  converged.value = false;
  initWeights();
  evaluateMetrics();
  lossHistory.value = [loss.value];
  drawPlot();
}

function resetAll() {
  points.value = makePresetPoints(datasetId.value);
  resetNetworkOnly();
}

function selectPreset(id) {
  datasetId.value = id;
  points.value = makePresetPoints(id);
  resetNetworkOnly();
  if (!reducedMotion) {
    startLoop();
  } else {
    stepEpochs(220);
  }
}

function onCanvasClick(e) {
  const cv = plotCanvasRef.value;
  if (!cv) return;
  const rect = cv.getBoundingClientRect();
  const nx = ((e.clientX - rect.left) / rect.width) * 2 - 1;
  const ny = 1 - ((e.clientY - rect.top) / rect.height) * 2;
  if (nx < -0.96 || nx > 0.96 || ny < -0.96 || ny > 0.96) return;

  // Automatically drop the opposite class of the current prediction to challenge the boundary
  const currentPred = forwardSingle(nx, ny).out >= 0.5 ? 1 : 0;
  const oppositeLabel = currentPred === 1 ? 0 : 1;

  points.value = [...points.value, { x: nx, y: ny, label: oppositeLabel, custom: true }];
  converged.value = false;
  maxEpochs.value = Math.max(maxEpochs.value, epoch.value + 900);
  evaluateMetrics();
  drawPlot();
  if (!isTraining.value && !reducedMotion) {
    startLoop();
  }
}

onMounted(() => {
  reducedMotion = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  points.value = makePresetPoints("xor");
  initWeights();
  evaluateMetrics();
  lossHistory.value = [loss.value];

  // Pre-train a crisp initial slice so first paint is never an empty noise square
  for (let i = 0; i < (reducedMotion ? 260 : 90); i++) {
    trainOneEpoch();
    if (converged.value) break;
  }
  drawPlot();

  if ("IntersectionObserver" in window && wellRef.value) {
    observer = new IntersectionObserver(
      (entries) => {
        isVisible = entries[0]?.isIntersecting ?? true;
        if (isVisible && isTraining.value && rafId === null) {
          rafId = requestAnimationFrame(tick);
        }
      },
      { threshold: 0.05 }
    );
    observer.observe(wellRef.value);
  }

  if (!reducedMotion && !converged.value) {
    startLoop();
  }
});

onBeforeUnmount(() => {
  stopLoop();
  if (observer) observer.disconnect();
});
</script>

<style scoped>
.boundary-head {
  align-items: flex-start;
  flex-wrap: wrap;
}

.boundary-title {
  font-family: var(--font-serif);
  font-size: var(--text-lg);
  font-weight: 500;
  color: var(--obsidian-ink);
  margin-bottom: 4px;
}

.dark-seg {
  background-color: var(--obsidian-surface);
  border-color: var(--obsidian-rule);
}

.dark-seg .segmented-btn {
  color: var(--obsidian-muted);
  padding: 5px 11px;
}

.dark-seg .segmented-btn:hover {
  color: var(--obsidian-ink);
}

.dark-seg .segmented-btn.active {
  background-color: var(--cobalt);
  color: #FFFFFF;
}

.boundary-stage {
  display: grid;
  grid-template-columns: minmax(0, 1.05fr) minmax(0, 0.95fr);
  gap: 18px;
  align-items: start;
}

.boundary-canvas {
  width: 100%;
  aspect-ratio: 1 / 1;
  border-radius: var(--radius-inner);
  border: 1px solid var(--obsidian-rule);
  display: block;
  cursor: crosshair;
}

.telemetry-col {
  display: flex;
  flex-direction: column;
  gap: 14px;
}

.telemetry-grid {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 10px;
  padding-bottom: 12px;
  border-bottom: 1px solid var(--obsidian-rule);
}

.tel-label {
  font-size: var(--text-sm);
  color: var(--obsidian-muted);
}

.tel-val {
  font-size: var(--text-base);
  font-weight: 600;
  color: var(--obsidian-ink);
  margin-top: 2px;
}

.loss-box {
  background-color: var(--obsidian-surface);
  border: 1px solid var(--obsidian-rule);
  border-radius: var(--radius-inner);
  padding: 10px 12px;
}

.loss-head {
  display: flex;
  justify-content: space-between;
  margin-bottom: 6px;
}

.loss-svg {
  width: 100%;
  height: 72px;
  display: block;
}

.legend-line {
  display: flex;
  flex-wrap: wrap;
  gap: 10px 14px;
  font-size: var(--text-sm);
  color: var(--obsidian-muted);
  padding-top: 8px;
  border-top: 1px solid var(--obsidian-rule);
}

.legend-item {
  display: inline-flex;
  align-items: center;
  gap: 6px;
}

.dot {
  width: 9px;
  height: 9px;
  border-radius: 50%;
  display: inline-block;
}

.dot-one {
  background-color: #60A5FA;
}

.dot-zero {
  background-color: #F87171;
}

.dot-custom {
  background-color: transparent;
  border: 1.5px solid #F3F1EA;
}

.contour-key {
  width: 14px;
  height: 2px;
  background-color: #F3F1EA;
  display: inline-block;
}

.boundary-controls {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  flex-wrap: wrap;
  padding-top: 12px;
  border-top: 1px solid var(--obsidian-rule);
}

@media screen and (max-width: 640px) {
  .boundary-stage {
    grid-template-columns: minmax(0, 1fr);
  }
}
</style>
