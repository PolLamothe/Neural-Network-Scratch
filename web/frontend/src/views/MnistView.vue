<template>
  <section class="page-head">
    <div>
      <h1 class="view-h1">MNIST Digit Workbench</h1>
      <p class="prose" style="margin-top: 8px;">
        Test the pure-NumPy <strong>MLP (92%)</strong> and <strong>CNN (94%)</strong> individually or side-by-side on hand-drawn digits and the 10,000-image MNIST test set.
      </p>
    </div>

    <div class="segmented" role="tablist" aria-label="Model selection">
      <button
        type="button"
        role="tab"
        class="segmented-btn"
        :class="{ active: modelMode === 'simple' }"
        :aria-selected="modelMode === 'simple'"
        @click="switchModelMode('simple')"
      >
        MLP (92%)
      </button>
      <button
        type="button"
        role="tab"
        class="segmented-btn"
        :class="{ active: modelMode === 'convolution' }"
        :aria-selected="modelMode === 'convolution'"
        @click="switchModelMode('convolution')"
      >
        CNN (94%)
      </button>
      <button
        type="button"
        role="tab"
        class="segmented-btn"
        :class="{ active: modelMode === 'compare' }"
        :aria-selected="modelMode === 'compare'"
        @click="switchModelMode('compare')"
      >
        Compare both
      </button>
    </div>
  </section>

  <section class="workbench">
    <div class="obsidian-well">
      <div class="well-header">
        <span class="well-title">Input stimulus</span>
        <div class="segmented dark-seg" role="tablist" aria-label="Input source">
          <button
            type="button"
            role="tab"
            class="segmented-btn"
            :class="{ active: inputSource === 'draw' }"
            @click="switchInputSource('draw')"
          >
            Draw
          </button>
          <button
            type="button"
            role="tab"
            class="segmented-btn"
            :class="{ active: inputSource === 'dataset' }"
            @click="switchInputSource('dataset')"
          >
            Test set
          </button>
        </div>
      </div>

      <div class="digit-stage">
        <div class="canvas-wrap">
          <canvas
            ref="drawCanvasRef"
            class="digit-canvas"
            :class="{ readonly: inputSource === 'dataset' }"
            width="280"
            height="280"
            aria-label="Handwritten digit drawing canvas"
            @pointerdown="onPointerDown"
            @pointermove="onPointerMove"
            @pointerup="onPointerUp"
            @pointercancel="onPointerUp"
          ></canvas>
          <span v-if="inputSource === 'draw' && !hasInkRef" class="canvas-cue" aria-hidden="true">
            Draw a digit (0 to 9)
          </span>
        </div>
      </div>

      <div class="tensor-strip">
        <div>
          <div class="well-title">Normalized 28x28 input</div>
          <div class="well-note">Bounding-box cropped and centered by center of mass.</div>
        </div>
        <canvas ref="previewCanvasRef" class="tensor-thumb" width="56" height="56" aria-label="28 by 28 normalized preview"></canvas>
      </div>

      <div class="btn-row">
        <template v-if="inputSource === 'draw'">
          <button type="button" class="btn btn-primary" :disabled="loading" @click="runDrawPrediction">
            {{ loading ? "Running..." : "Predict digit" }}
          </button>
          <button type="button" class="btn" :disabled="loading" @click="clearDrawing">
            Clear
          </button>
        </template>
        <template v-else>
          <button type="button" class="btn btn-primary" :disabled="loading" @click="loadDatasetSample">
            {{ loading ? "Loading..." : "Next test digit" }}
          </button>
        </template>
      </div>

      <p v-if="errorMsg" class="notice is-error" role="alert">{{ errorMsg }}</p>
    </div>

    <div class="readout-pane">
      <!-- Single-model view (MLP or CNN) -->
      <template v-if="modelMode !== 'compare'">
        <div class="verdict-bar">
          <div class="verdict-main">
            <span class="meta-line">Predicted digit</span>
            <span class="verdict-value" :class="singleVerdictClass">{{ singlePredictionLabel }}</span>
          </div>
          <div class="verdict-status" :class="singleVerdictClass">
            <span v-if="truthDigit !== null">
              Ground truth {{ truthDigit }} ({{ singleIsCorrect ? "correct" : "miss" }})
            </span>
            <span v-else-if="activeScores.length">Live drawing</span>
            <span v-else>Draw a digit or pick a test sample</span>
            <span v-if="singleLatencyMs !== null"> · {{ singleLatencyMs }} ms NumPy</span>
          </div>
        </div>

        <div>
          <h2 class="section-h2" style="margin-bottom: 12px;">
            {{ modelMode === "simple" ? "MLP output activations (784 to 100 to 10)" : "CNN output activations (3 Conv blocks to 128 to 10)" }}
          </h2>
          <ActivationBars
            :labels="DIGIT_LABELS"
            :scores="activeScores"
            :truth-index="truthDigit"
            :compact="true"
          />
        </div>
      </template>

      <!-- Side-by-side Compare mode -->
      <template v-else>
        <div class="verdict-bar">
          <div class="verdict-main">
            <span class="meta-line">MLP vs CNN comparison</span>
          </div>
          <div class="verdict-status">
            <span v-if="truthDigit !== null">Ground truth: {{ truthDigit }}</span>
            <span v-else-if="mlpScores.length">Same 28x28 drawing evaluated on both networks</span>
            <span v-else>Draw a digit or sample the test set</span>
          </div>
        </div>

        <div class="compare-columns">
          <div class="compare-col">
            <div class="well-header">
              <h2 class="section-h2">MLP (92%)</h2>
              <span class="verdict-status" :class="verdictClassFor(mlpScores)">
                Predicted {{ predictionOf(mlpScores) }}
                <template v-if="mlpLatencyMs !== null"> · {{ mlpLatencyMs }} ms</template>
              </span>
            </div>
            <ActivationBars
              :labels="DIGIT_LABELS"
              :scores="mlpScores"
              :truth-index="truthDigit"
              :compact="true"
            />
          </div>

          <div class="compare-col">
            <div class="well-header">
              <h2 class="section-h2">CNN (94%)</h2>
              <span class="verdict-status" :class="verdictClassFor(cnnScores)">
                Predicted {{ predictionOf(cnnScores) }}
                <template v-if="cnnLatencyMs !== null"> · {{ cnnLatencyMs }} ms</template>
              </span>
            </div>
            <ActivationBars
              :labels="DIGIT_LABELS"
              :scores="cnnScores"
              :truth-index="truthDigit"
              :compact="true"
            />
          </div>
        </div>
      </template>

      <!-- Feature Maps (CNN & Compare modes) -->
      <div v-if="modelMode !== 'simple'" class="feature-block">
        <h2 class="section-h2">Layer-1 Convolutional Feature Maps</h2>
        <p class="meta-line" style="margin-top: 4px;">
          ReLU outputs from the four 3x3 kernels of the first convolutional layer (28x28).
        </p>
        <div v-if="featureMaps.length" class="feature-grid">
          <figure v-for="(map, idx) in featureMaps" :key="idx" class="feature-figure">
            <canvas
              :ref="(el) => setFeatureCanvas(el, idx)"
              :width="map[0]?.length || 28"
              :height="map.length || 28"
            ></canvas>
            <figcaption class="feature-caption">
              Filter {{ idx + 1 }} · max {{ mapMax(map).toFixed(2) }}
            </figcaption>
          </figure>
        </div>
        <p v-else class="meta-line" style="margin-top: 12px;">
          Feature maps appear here after running an inference.
        </p>
      </div>
    </div>
  </section>
</template>

<script setup>
import { computed, nextTick, onBeforeUnmount, onMounted, ref, watch } from "vue";
import { useRouter } from "vue-router";
import ActivationBars from "../components/ActivationBars.vue";
import { apiUrl } from "../lib/appBase";

const props = defineProps({
  initialMode: { type: String, default: "convolution" },
});

const router = useRouter();
const DIGIT_LABELS = ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9"];

const modelMode = ref(props.initialMode);
const inputSource = ref("dataset");
const loading = ref(false);
const errorMsg = ref("");
const hasInkRef = ref(false);

const drawCanvasRef = ref(null);
const previewCanvasRef = ref(null);
const featureCanvasRefs = ref([]);

const mlpScores = ref([]);
const cnnScores = ref([]);
const mlpLatencyMs = ref(null);
const cnnLatencyMs = ref(null);
const featureMaps = ref([]);
const truthDigit = ref(null);
const lastGrid = ref(null);

let isDrawing = false;
let hasInk = false;
let autoPredictTimer = null;

watch(
  () => props.initialMode,
  (next) => {
    if (next && next !== modelMode.value) {
      modelMode.value = next;
      if (lastGrid.value) {
        predictExistingGrid(lastGrid.value, truthDigit.value);
      }
    }
  }
);

const activeScores = computed(() =>
  modelMode.value === "simple" ? mlpScores.value : cnnScores.value
);

const singleLatencyMs = computed(() =>
  modelMode.value === "simple" ? mlpLatencyMs.value : cnnLatencyMs.value
);

function predictionOf(scores) {
  if (!scores.length) return "-";
  let best = 0;
  for (let i = 1; i < scores.length; i++) {
    if (scores[i] > scores[best]) best = i;
  }
  return String(best);
}

function verdictClassFor(scores) {
  if (!scores.length || truthDigit.value === null) return "";
  return Number(predictionOf(scores)) === truthDigit.value ? "is-correct" : "is-wrong";
}

const singlePredictionLabel = computed(() => predictionOf(activeScores.value));
const singleIsCorrect = computed(
  () =>
    activeScores.value.length > 0 &&
    truthDigit.value !== null &&
    Number(singlePredictionLabel.value) === truthDigit.value
);
const singleVerdictClass = computed(() => verdictClassFor(activeScores.value));

function setFeatureCanvas(el, idx) {
  if (el) featureCanvasRefs.value[idx] = el;
}

function mapMax(matrix) {
  let maxVal = 0;
  for (let y = 0; y < matrix.length; y++) {
    for (let x = 0; x < matrix[y].length; x++) {
      if (matrix[y][x] > maxVal) maxVal = matrix[y][x];
    }
  }
  return maxVal;
}

function paintFeatureMaps() {
  featureMaps.value.forEach((matrix, idx) => {
    const cv = featureCanvasRefs.value[idx];
    if (!cv) return;
    const rows = matrix.length;
    const cols = rows > 0 ? matrix[0].length : 0;
    const ctx = cv.getContext("2d");
    const img = ctx.createImageData(cols, rows);
    const maxVal = mapMax(matrix);

    for (let y = 0; y < rows; y++) {
      for (let x = 0; x < cols; x++) {
        const norm = maxVal > 1e-8 ? Math.max(0, matrix[y][x] / maxVal) : 0;
        const p = (y * cols + x) * 4;
        // Obsidian -> cobalt -> pale paper highlight
        img.data[p] = Math.round(17 + 226 * Math.pow(norm, 1.55));
        img.data[p + 1] = Math.round(18 + 223 * Math.pow(norm, 1.05));
        img.data[p + 2] = Math.round(21 + 234 * Math.pow(norm, 0.55));
        img.data[p + 3] = 255;
      }
    }
    ctx.putImageData(img, 0, 0);
  });
}

function resetCanvases() {
  const dc = drawCanvasRef.value;
  if (dc) {
    const ctx = dc.getContext("2d", { willReadFrequently: true });
    ctx.fillStyle = "#000000";
    ctx.fillRect(0, 0, dc.width, dc.height);
  }
  const pc = previewCanvasRef.value;
  if (pc) {
    const pctx = pc.getContext("2d");
    pctx.fillStyle = "#000000";
    pctx.fillRect(0, 0, pc.width, pc.height);
  }
  hasInk = false;
  hasInkRef.value = false;
}

function renderGridToCanvas(grid28, canvasEl) {
  if (!canvasEl) return;
  const off = document.createElement("canvas");
  off.width = 28;
  off.height = 28;
  const octx = off.getContext("2d");
  const imgData = octx.createImageData(28, 28);

  for (let y = 0; y < 28; y++) {
    for (let x = 0; x < 28; x++) {
      const v = Math.max(0, Math.min(255, Math.round(grid28[y][x] * 255)));
      const idx = (y * 28 + x) * 4;
      imgData.data[idx] = v;
      imgData.data[idx + 1] = v;
      imgData.data[idx + 2] = v;
      imgData.data[idx + 3] = 255;
    }
  }
  octx.putImageData(imgData, 0, 0);

  const ctx = canvasEl.getContext("2d");
  ctx.imageSmoothingEnabled = false;
  ctx.clearRect(0, 0, canvasEl.width, canvasEl.height);
  ctx.drawImage(off, 0, 0, canvasEl.width, canvasEl.height);
}

function extractNormalized28x28() {
  const canvas = drawCanvasRef.value;
  if (!canvas) return null;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  const w = canvas.width;
  const h = canvas.height;
  const src = ctx.getImageData(0, 0, w, h).data;

  let minX = w;
  let minY = h;
  let maxX = -1;
  let maxY = -1;

  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      if (src[(y * w + x) * 4] > 10) {
        if (x < minX) minX = x;
        if (x > maxX) maxX = x;
        if (y < minY) minY = y;
        if (y > maxY) maxY = y;
      }
    }
  }

  if (maxX < minX || maxY < minY) return null;

  const boxW = maxX - minX + 1;
  const boxH = maxY - minY + 1;
  const scale = 20 / Math.max(boxW, boxH);
  const scaledW = Math.max(1, Math.round(boxW * scale));
  const scaledH = Math.max(1, Math.round(boxH * scale));

  const tmp = document.createElement("canvas");
  tmp.width = 28;
  tmp.height = 28;
  const tctx = tmp.getContext("2d", { willReadFrequently: true });
  tctx.fillStyle = "#000000";
  tctx.fillRect(0, 0, 28, 28);
  tctx.imageSmoothingEnabled = true;
  tctx.imageSmoothingQuality = "high";

  const offsetX = Math.floor((28 - scaledW) / 2);
  const offsetY = Math.floor((28 - scaledH) / 2);
  tctx.drawImage(canvas, minX, minY, boxW, boxH, offsetX, offsetY, scaledW, scaledH);

  const d = tctx.getImageData(0, 0, 28, 28).data;
  let mass = 0;
  let sumX = 0;
  let sumY = 0;
  for (let y = 0; y < 28; y++) {
    for (let x = 0; x < 28; x++) {
      const v = d[(y * 28 + x) * 4] / 255;
      mass += v;
      sumX += x * v;
      sumY += y * v;
    }
  }

  const shiftX = mass > 0 ? Math.round(13.5 - sumX / mass) : 0;
  const shiftY = mass > 0 ? Math.round(13.5 - sumY / mass) : 0;

  const centered = document.createElement("canvas");
  centered.width = 28;
  centered.height = 28;
  const cctx = centered.getContext("2d", { willReadFrequently: true });
  cctx.fillStyle = "#000000";
  cctx.fillRect(0, 0, 28, 28);
  cctx.drawImage(tmp, shiftX, shiftY);

  const finalData = cctx.getImageData(0, 0, 28, 28).data;
  const grid = [];
  for (let y = 0; y < 28; y++) {
    const row = [];
    for (let x = 0; x < 28; x++) {
      row.push(Number((finalData[(y * 28 + x) * 4] / 255).toFixed(4)));
    }
    grid.push(row);
  }
  return grid;
}

async function predictExistingGrid(grid, truth = null) {
  errorMsg.value = "";
  loading.value = true;
  lastGrid.value = grid;
  truthDigit.value = truth;
  renderGridToCanvas(grid, previewCanvasRef.value);

  try {
    const res = await fetch(apiUrl(`numberDetection/${modelMode.value}/predict`), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ pixels: grid }),
    });
    const payload = await res.json();
    if (!res.ok) throw new Error(payload.description || `HTTP ${res.status}`);

    if (modelMode.value === "simple") {
      mlpScores.value = payload.agentAnswer;
      mlpLatencyMs.value = payload.inferenceMs ?? null;
    } else if (modelMode.value === "convolution") {
      cnnScores.value = payload.agentAnswer;
      cnnLatencyMs.value = payload.inferenceMs ?? null;
      featureMaps.value = payload.convolution || [];
      await nextTick();
      paintFeatureMaps();
    } else {
      mlpScores.value = payload.mlp.agentAnswer;
      mlpLatencyMs.value = payload.mlp.inferenceMs ?? null;
      cnnScores.value = payload.cnn.agentAnswer;
      cnnLatencyMs.value = payload.cnn.inferenceMs ?? null;
      featureMaps.value = payload.cnn.convolution || [];
      await nextTick();
      paintFeatureMaps();
    }
  } catch (err) {
    errorMsg.value = `Prediction failed: ${err.message}`;
  } finally {
    loading.value = false;
  }
}

async function runDrawPrediction() {
  const grid = extractNormalized28x28();
  if (!grid) {
    errorMsg.value = "Draw a digit on the canvas first.";
    return;
  }
  await predictExistingGrid(grid, null);
}

async function loadDatasetSample() {
  errorMsg.value = "";
  loading.value = true;
  try {
    const res = await fetch(apiUrl(`numberDetection/${modelMode.value}/getData`), {
      cache: "no-store",
    });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const payload = await res.json();
    const grid = payload.data.data;
    lastGrid.value = grid;
    truthDigit.value = payload.data.rightAnswer;

    renderGridToCanvas(grid, drawCanvasRef.value);
    renderGridToCanvas(grid, previewCanvasRef.value);

    if (modelMode.value === "simple") {
      mlpScores.value = payload.agentAnswer;
      mlpLatencyMs.value = payload.inferenceMs ?? null;
    } else if (modelMode.value === "convolution") {
      cnnScores.value = payload.agentAnswer;
      cnnLatencyMs.value = payload.inferenceMs ?? null;
      featureMaps.value = payload.convolution || [];
      await nextTick();
      paintFeatureMaps();
    } else {
      mlpScores.value = payload.mlp.agentAnswer;
      mlpLatencyMs.value = payload.mlp.inferenceMs ?? null;
      cnnScores.value = payload.cnn.agentAnswer;
      cnnLatencyMs.value = payload.cnn.inferenceMs ?? null;
      featureMaps.value = payload.cnn.convolution || [];
      await nextTick();
      paintFeatureMaps();
    }
  } catch (err) {
    errorMsg.value = `Failed to load MNIST sample: ${err.message}`;
  } finally {
    loading.value = false;
  }
}

function clearDrawing() {
  if (autoPredictTimer) clearTimeout(autoPredictTimer);
  errorMsg.value = "";
  resetCanvases();
  lastGrid.value = null;
  truthDigit.value = null;
  mlpScores.value = [];
  cnnScores.value = [];
  mlpLatencyMs.value = null;
  cnnLatencyMs.value = null;
  featureMaps.value = [];
}

function switchModelMode(next) {
  if (next === modelMode.value) return;
  modelMode.value = next;
  router.replace(`/numberDetection/${next}`);
  if (lastGrid.value) {
    predictExistingGrid(lastGrid.value, truthDigit.value);
  }
}

function switchInputSource(next) {
  if (next === inputSource.value) return;
  inputSource.value = next;
  if (next === "draw") {
    clearDrawing();
  } else {
    loadDatasetSample();
  }
}

function canvasCoords(e) {
  const rect = drawCanvasRef.value.getBoundingClientRect();
  return {
    x: ((e.clientX - rect.left) / rect.width) * drawCanvasRef.value.width,
    y: ((e.clientY - rect.top) / rect.height) * drawCanvasRef.value.height,
  };
}

function onPointerDown(e) {
  if (inputSource.value !== "draw") return;
  e.preventDefault();
  drawCanvasRef.value.setPointerCapture(e.pointerId);
  isDrawing = true;
  hasInk = true;
  hasInkRef.value = true;
  if (autoPredictTimer) clearTimeout(autoPredictTimer);

  const ctx = drawCanvasRef.value.getContext("2d", { willReadFrequently: true });
  const { x, y } = canvasCoords(e);
  ctx.strokeStyle = "#FFFFFF";
  ctx.fillStyle = "#FFFFFF";
  ctx.lineWidth = 22;
  ctx.lineCap = "round";
  ctx.lineJoin = "round";

  ctx.beginPath();
  ctx.arc(x, y, 11, 0, Math.PI * 2);
  ctx.fill();

  ctx.beginPath();
  ctx.moveTo(x, y);
}

function onPointerMove(e) {
  if (!isDrawing || inputSource.value !== "draw") return;
  e.preventDefault();
  const ctx = drawCanvasRef.value.getContext("2d", { willReadFrequently: true });
  const { x, y } = canvasCoords(e);
  ctx.lineTo(x, y);
  ctx.stroke();
}

function onPointerUp() {
  if (!isDrawing) return;
  isDrawing = false;
  if (hasInk && inputSource.value === "draw") {
    autoPredictTimer = setTimeout(() => {
      runDrawPrediction();
    }, 180);
  }
}

onMounted(() => {
  resetCanvases();
  loadDatasetSample();
});

onBeforeUnmount(() => {
  if (autoPredictTimer) clearTimeout(autoPredictTimer);
});
</script>

<style scoped>
.dark-seg {
  background-color: var(--obsidian-surface);
  border-color: var(--obsidian-rule);
}

.dark-seg .segmented-btn {
  color: var(--obsidian-muted);
}

.dark-seg .segmented-btn:hover {
  color: var(--obsidian-ink);
}

.dark-seg .segmented-btn.active {
  background-color: var(--cobalt);
  color: #FFFFFF;
}

.canvas-wrap {
  position: relative;
  display: inline-block;
}

.canvas-cue {
  position: absolute;
  inset: 0;
  display: flex;
  align-items: center;
  justify-content: center;
  color: var(--obsidian-muted);
  font-size: var(--text-sm);
  pointer-events: none;
  user-select: none;
}
</style>
