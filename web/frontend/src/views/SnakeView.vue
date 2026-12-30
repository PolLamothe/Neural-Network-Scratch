<template>
  <section class="page-head">
    <div>
      <h1 class="view-h1">Snake AI Replay</h1>
      <p class="prose" style="margin-top: 8px;">
        Full-game visualizer for the archived <strong>30 to 30 to 4</strong> FNN agent on a 5x5 board, benchmarked at <strong>23.33 / 25</strong> average length over 500 games.
      </p>
    </div>

    <button type="button" class="btn btn-primary" :disabled="loading" @click="loadNewGame">
      {{ loading ? "Simulating..." : "Simulate new game" }}
    </button>
  </section>

  <section class="workbench">
    <div class="obsidian-well">
      <div class="well-header">
        <span class="well-title">5x5 environment state</span>
        <span class="well-note tabular">Turn {{ currentIndex + 1 }} / {{ frames.length || 0 }}</span>
      </div>

      <div class="snake-board" aria-label="5 by 5 Snake game grid">
        <div
          v-for="cell in boardCells"
          :key="cell.key"
          class="snake-cell"
          :class="cell.cls"
          :style="cell.style"
        >
          {{ cell.text }}
        </div>
      </div>

      <p v-if="errorMsg" class="notice is-error" role="alert">{{ errorMsg }}</p>
    </div>

    <div class="readout-pane">
      <div class="metrics-strip">
        <div>
          <div class="metric-cell-label">Turn</div>
          <div class="metric-cell-val">{{ frames.length ? currentIndex + 1 : 0 }} / {{ frames.length }}</div>
        </div>
        <div>
          <div class="metric-cell-label">Snake length</div>
          <div class="metric-cell-val">{{ snake.length }} / 25</div>
        </div>
        <div>
          <div class="metric-cell-label">State</div>
          <div class="metric-cell-val" :style="{ color: statusColor }">{{ statusLabel }}</div>
        </div>
      </div>

      <div class="btn-row">
        <button
          type="button"
          class="btn btn-primary"
          :disabled="!frames.length"
          @click="isPlaying ? pause() : play()"
        >
          {{ isPlaying ? "Pause" : "Play" }}
        </button>
        <button type="button" class="btn btn-subtle" :disabled="!frames.length" @click="reset">
          Reset
        </button>
        <button type="button" class="btn btn-subtle" :disabled="currentIndex <= 0" @click="step(-1)">
          Prev
        </button>
        <button
          type="button"
          class="btn btn-subtle"
          :disabled="currentIndex >= frames.length - 1"
          @click="step(1)"
        >
          Next
        </button>
        <button type="button" class="btn btn-subtle" :disabled="!frames.length" @click="jumpEnd">
          End
        </button>
      </div>

      <div class="slider-field">
        <div class="slider-head">
          <label for="snakeTimeline">Timeline</label>
          <span>{{ progressPct }}%</span>
        </div>
        <input
          id="snakeTimeline"
          type="range"
          min="0"
          :max="Math.max(frames.length - 1, 0)"
          :value="currentIndex"
          :disabled="!frames.length"
          @input="onScrub"
        />
      </div>

      <div class="slider-field">
        <div class="slider-head">
          <label for="snakeSpeed">Step interval</label>
          <span>{{ speedMs }} ms</span>
        </div>
        <input
          id="snakeSpeed"
          type="range"
          min="40"
          max="600"
          step="20"
          :value="speedMs"
          @input="onSpeedChange"
        />
      </div>

      <p v-if="isVictory" class="notice is-success">
        Victory: the agent filled all 25 cells of the 5x5 grid.
      </p>
      <p v-else-if="collision" class="notice is-error">
        {{ collision.message }}
      </p>

      <div class="kbd-row">
        <span><kbd>Space</kbd> Play / Pause</span>
        <span><kbd>←</kbd> <kbd>→</kbd> Step</span>
        <span><kbd>Home</kbd> / <kbd>End</kbd> Bounds</span>
        <span><kbd>R</kbd> New game</span>
      </div>
    </div>
  </section>
</template>

<script setup>
import { computed, onBeforeUnmount, onMounted, ref } from "vue";
import { apiUrl } from "../lib/appBase";

const GAME_SIZE = 5;

const frames = ref([]);
const currentIndex = ref(0);
const isPlaying = ref(false);
const speedMs = ref(140);
const loading = ref(false);
const errorMsg = ref("");
let timer = null;

const currentFrame = computed(() => frames.value[currentIndex.value] || { snake: [], fruit: null });
const snake = computed(() => currentFrame.value.snake || []);
const fruit = computed(() => currentFrame.value.fruit || null);
const isVictory = computed(() => snake.value.length === GAME_SIZE * GAME_SIZE);

const collision = computed(() => {
  if (isVictory.value || snake.value.length < 2) return null;
  const [hx, hy] = snake.value[snake.value.length - 1];
  if (hx < 0 || hx >= GAME_SIZE || hy < 0 || hy >= GAME_SIZE) {
    const [px, py] = snake.value[snake.value.length - 2];
    return { position: [px, py], message: `Wall collision after (${px}, ${py}).` };
  }
  for (let i = 0; i < snake.value.length - 1; i++) {
    const [bx, by] = snake.value[i];
    if (hx === bx && hy === by) {
      return { position: [hx, hy], message: `Self collision at (${hx}, ${hy}).` };
    }
  }
  return null;
});

const statusLabel = computed(() => {
  if (loading.value) return "Loading";
  if (isVictory.value) return "Victory";
  if (collision.value) return "Collision";
  if (!frames.value.length) return "Idle";
  return currentIndex.value === frames.value.length - 1 ? "Finished" : "Playing";
});

const statusColor = computed(() => {
  if (isVictory.value) return "var(--correct)";
  if (collision.value) return "var(--wrong)";
  return "var(--ink)";
});

const progressPct = computed(() => {
  if (frames.value.length <= 1) return 0;
  return Math.round((currentIndex.value / (frames.value.length - 1)) * 100);
});

function bodyBg(idx, total, victory) {
  const ratio = idx / Math.max(total - 1, 1);
  if (victory) {
    return `hsl(145, 65%, ${24 + 28 * ratio}%)`;
  }
  // Deep navy-cobalt tail -> bright electric cobalt near head
  return `hsl(${226 - 10 * ratio}, ${78 + 14 * ratio}%, ${24 + 34 * ratio}%)`;
}

const boardCells = computed(() => {
  const grid = [];
  for (let y = 0; y < GAME_SIZE; y++) {
    for (let x = 0; x < GAME_SIZE; x++) {
      grid.push({ key: `${x}-${y}`, cls: "", style: {}, text: "" });
    }
  }

  const s = snake.value;
  for (let i = 0; i < s.length - 1; i++) {
    const [x, y] = s[i];
    if (x >= 0 && x < GAME_SIZE && y >= 0 && y < GAME_SIZE) {
      const cell = grid[y * GAME_SIZE + x];
      cell.style = {
        backgroundColor: bodyBg(i, s.length, isVictory.value),
        borderColor: "rgba(255, 255, 255, 0.16)",
      };
    }
  }

  if (s.length > 0) {
    const [hx, hy] = s[s.length - 1];
    if (hx >= 0 && hx < GAME_SIZE && hy >= 0 && hy < GAME_SIZE) {
      const cell = grid[hy * GAME_SIZE + hx];
      cell.cls = isVictory.value ? "is-victory-head" : "is-head";
      cell.style = {};
    }
  }

  if (!isVictory.value && Array.isArray(fruit.value) && fruit.value.length === 2) {
    const [fx, fy] = fruit.value;
    if (fx >= 0 && fx < GAME_SIZE && fy >= 0 && fy < GAME_SIZE) {
      grid[fy * GAME_SIZE + fx].cls = "is-food";
    }
  }

  if (collision.value) {
    const [cx, cy] = collision.value.position;
    if (cx >= 0 && cx < GAME_SIZE && cy >= 0 && cy < GAME_SIZE) {
      const cell = grid[cy * GAME_SIZE + cx];
      cell.cls = "is-collision";
      cell.style = {};
      cell.text = "✕";
    }
  }

  return grid;
});

function pause() {
  isPlaying.value = false;
  if (timer) {
    clearInterval(timer);
    timer = null;
  }
}

function play() {
  if (isPlaying.value || !frames.value.length) return;
  if (currentIndex.value >= frames.value.length - 1) {
    currentIndex.value = 0;
  }
  isPlaying.value = true;
  timer = setInterval(() => {
    if (currentIndex.value < frames.value.length - 1) {
      currentIndex.value += 1;
    } else {
      pause();
    }
  }, speedMs.value);
}

function reset() {
  pause();
  currentIndex.value = 0;
}

function step(delta) {
  pause();
  currentIndex.value = Math.max(0, Math.min(frames.value.length - 1, currentIndex.value + delta));
}

function jumpEnd() {
  pause();
  if (frames.value.length) currentIndex.value = frames.value.length - 1;
}

function onScrub(e) {
  pause();
  currentIndex.value = Number(e.target.value);
}

function onSpeedChange(e) {
  speedMs.value = Number(e.target.value);
  if (isPlaying.value) {
    pause();
    play();
  }
}

async function loadNewGame() {
  pause();
  errorMsg.value = "";
  loading.value = true;
  try {
    const res = await fetch(apiUrl("snake/getData"), { cache: "no-store" });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    if (!Array.isArray(data) || !data.length) throw new Error("Empty replay data");
    frames.value = data;
    currentIndex.value = 0;
    play();
  } catch (err) {
    errorMsg.value = `Failed to load game replay: ${err.message}`;
  } finally {
    loading.value = false;
  }
}

function onKeydown(e) {
  if (e.target && ["INPUT", "TEXTAREA", "BUTTON"].includes(e.target.tagName)) return;
  if (e.code === "Space") {
    e.preventDefault();
    isPlaying.value ? pause() : play();
  } else if (e.code === "ArrowLeft") {
    e.preventDefault();
    step(-1);
  } else if (e.code === "ArrowRight") {
    e.preventDefault();
    step(1);
  } else if (e.code === "Home") {
    e.preventDefault();
    reset();
  } else if (e.code === "End") {
    e.preventDefault();
    jumpEnd();
  } else if (e.code === "KeyR" && !loading.value) {
    e.preventDefault();
    loadNewGame();
  }
}

onMounted(() => {
  window.addEventListener("keydown", onKeydown);
  loadNewGame();
});

onBeforeUnmount(() => {
  pause();
  window.removeEventListener("keydown", onKeydown);
});
</script>
