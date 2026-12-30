<template>
  <section class="page-head">
    <div>
      <h1 class="view-h1">Vehicle RGB Classifier</h1>
      <p class="prose" style="margin-top: 8px;">
        Four-block convolutional network over <strong>64x64 RGB</strong> images (16 / 32 / 64 / 128 filters to 256 to 3), verified at <strong>77%</strong> test accuracy across airplanes, ships, and cars.
      </p>
    </div>

    <div class="segmented" role="tablist" aria-label="Image source">
      <button
        type="button"
        role="tab"
        class="segmented-btn"
        :class="{ active: mode === 'dataset' }"
        :aria-selected="mode === 'dataset'"
        @click="setMode('dataset')"
      >
        Test set sample
      </button>
      <button
        type="button"
        role="tab"
        class="segmented-btn"
        :class="{ active: mode === 'upload' }"
        :aria-selected="mode === 'upload'"
        @click="setMode('upload')"
      >
        Upload image
      </button>
    </div>
  </section>

  <section class="workbench">
    <div class="obsidian-well">
      <div class="well-header">
        <span class="well-title">Input image</span>
        <span class="well-note">Resized to 64x64 RGB</span>
      </div>

      <div class="specimen-box">
        <img v-if="previewSrc" :src="previewSrc" alt="Vehicle specimen preview" />
        <span v-else class="well-note">Select or drop an image to classify</span>
      </div>

      <div v-if="mode === 'dataset'" class="btn-row">
        <button type="button" class="btn btn-primary" :disabled="loading" @click="loadRandomSample">
          {{ loading ? "Running CNN..." : "Next random sample" }}
        </button>
      </div>

      <label
        v-else
        class="dropzone"
        :class="{ dragover: isDragging }"
        for="vehicleFileInput"
        @dragenter.prevent="isDragging = true"
        @dragover.prevent="isDragging = true"
        @dragleave.prevent="isDragging = false"
        @drop.prevent="onDrop"
      >
        <strong>Drop a photo here or click to browse</strong>
        <span>JPEG, PNG, or WebP up to 5 MB</span>
        <input
          id="vehicleFileInput"
          type="file"
          accept="image/jpeg,image/png,image/webp"
          class="sr-only"
          @change="onFilePick"
        />
      </label>

      <p v-if="errorMsg" class="notice is-error" role="alert">{{ errorMsg }}</p>
    </div>

    <div class="readout-pane">
      <div class="verdict-bar">
        <div class="verdict-main">
          <span class="meta-line">Predicted class</span>
          <span class="verdict-value" :class="verdictClass">{{ predictedLabel }}</span>
        </div>
        <div class="verdict-status" :class="verdictClass">
          <span v-if="truthClass">
            Ground truth {{ LABELS[truthClass] }} ({{ isCorrect ? "correct" : "miss" }})
          </span>
          <span v-else-if="scores.length">Uploaded photo</span>
          <span v-else>Waiting for image</span>
          <span v-if="latencyMs !== null"> · {{ latencyMs }} ms NumPy</span>
        </div>
      </div>

      <div>
        <h2 class="section-h2" style="margin-bottom: 12px;">Class activations</h2>
        <ActivationBars :labels="CLASS_LABELS" :scores="scores" :truth-index="truthIndex" />
      </div>
    </div>
  </section>
</template>

<script setup>
import { computed, onBeforeUnmount, onMounted, ref } from "vue";
import ActivationBars from "../components/ActivationBars.vue";
import { apiUrl } from "../lib/appBase";

const CLASSES = ["airplanes", "ships", "cars"];
const LABELS = { airplanes: "Airplane", ships: "Ship", cars: "Car" };
const CLASS_LABELS = ["Airplane", "Ship", "Car"];

const mode = ref("dataset");
const loading = ref(false);
const errorMsg = ref("");
const previewSrc = ref("");
const scores = ref([]);
const truthClass = ref(null);
const latencyMs = ref(null);
const isDragging = ref(false);
let localObjectUrl = null;

const bestIndex = computed(() => {
  if (!scores.value.length) return -1;
  let best = 0;
  for (let i = 1; i < scores.value.length; i++) {
    if (scores.value[i] > scores.value[best]) best = i;
  }
  return best;
});

const predictedLabel = computed(() =>
  bestIndex.value >= 0 ? CLASS_LABELS[bestIndex.value] : "-"
);

const truthIndex = computed(() =>
  truthClass.value ? CLASSES.indexOf(truthClass.value) : null
);

const isCorrect = computed(
  () => bestIndex.value >= 0 && truthClass.value && CLASSES[bestIndex.value] === truthClass.value
);

const verdictClass = computed(() => {
  if (bestIndex.value < 0 || !truthClass.value) return "";
  return isCorrect.value ? "is-correct" : "is-wrong";
});

function revokeObjectUrl() {
  if (localObjectUrl) {
    URL.revokeObjectURL(localObjectUrl);
    localObjectUrl = null;
  }
}

async function loadRandomSample() {
  errorMsg.value = "";
  loading.value = true;
  revokeObjectUrl();

  try {
    const metaRes = await fetch(apiUrl("vehiculeDetection/getRandomImage"), { cache: "no-store" });
    if (!metaRes.ok) throw new Error(`HTTP ${metaRes.status}`);
    const imageData = await metaRes.json();

    const imgUrl = apiUrl(
      `vehiculeDetection/img/${encodeURIComponent(imageData.object)}/${encodeURIComponent(imageData.file)}`
    );
    previewSrc.value = imgUrl;

    const predRes = await fetch(
      apiUrl(
        `vehiculeDetection/getNetworkResult/${encodeURIComponent(imageData.object)}/${encodeURIComponent(imageData.file)}`
      ),
      { cache: "no-store" }
    );
    if (!predRes.ok) throw new Error(`Inference HTTP ${predRes.status}`);
    const headerMs = predRes.headers.get("X-Inference-Ms");
    latencyMs.value = headerMs ? Number(headerMs) : null;
    scores.value = await predRes.json();
    truthClass.value = imageData.object;
  } catch (err) {
    errorMsg.value = `Failed to classify test image: ${err.message}`;
  } finally {
    loading.value = false;
  }
}

async function classifyUploadedFile(file) {
  if (!file) return;
  errorMsg.value = "";
  if (file.size > 5 * 1024 * 1024) {
    errorMsg.value = "File exceeds the 5 MB limit.";
    return;
  }

  revokeObjectUrl();
  localObjectUrl = URL.createObjectURL(file);
  previewSrc.value = localObjectUrl;
  truthClass.value = null;

  const form = new FormData();
  form.append("image", file);

  loading.value = true;
  try {
    const res = await fetch(apiUrl("vehiculeDetection/predict"), {
      method: "POST",
      body: form,
    });
    const payload = await res.json();
    if (!res.ok) throw new Error(payload.description || `HTTP ${res.status}`);
    scores.value = payload.scores;
    latencyMs.value = payload.inferenceMs ?? null;
  } catch (err) {
    errorMsg.value = `Upload prediction failed: ${err.message}`;
  } finally {
    loading.value = false;
  }
}

function setMode(next) {
  mode.value = next;
  errorMsg.value = "";
  if (next === "dataset") {
    loadRandomSample();
  } else {
    scores.value = [];
    truthClass.value = null;
    latencyMs.value = null;
  }
}

function onFilePick(e) {
  const file = e.target.files && e.target.files[0];
  if (file) classifyUploadedFile(file);
  e.target.value = "";
}

function onDrop(e) {
  isDragging.value = false;
  const file = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
  if (file) classifyUploadedFile(file);
}

onMounted(() => {
  loadRandomSample();
});

onBeforeUnmount(revokeObjectUrl);
</script>
