<template>
  <div class="act-list">
    <div
      v-for="(item, idx) in rows"
      :key="item.key"
      class="act-row"
      :class="[compact ? 'compact' : '', rowState(idx)]"
    >
      <span class="act-label">{{ item.label }}</span>
      <div class="act-track">
        <div class="act-fill" :style="{ width: `${item.pct}%` }"></div>
      </div>
      <span class="act-score">{{ item.formatted }}</span>
    </div>
  </div>
</template>

<script setup>
import { computed } from "vue";

const props = defineProps({
  labels: { type: Array, required: true },
  scores: { type: Array, default: () => [] },
  truthIndex: { type: Number, default: null },
  compact: { type: Boolean, default: false },
});

const bestIndex = computed(() => {
  if (!props.scores.length) return -1;
  let best = 0;
  for (let i = 1; i < props.scores.length; i++) {
    if (props.scores[i] > props.scores[best]) best = i;
  }
  return best;
});

const rows = computed(() =>
  props.labels.map((label, idx) => {
    const raw = idx < props.scores.length ? Number(props.scores[idx]) : 0;
    const clamped = Math.max(0, Math.min(1, Number.isFinite(raw) ? raw : 0));
    return {
      key: `${label}-${idx}`,
      label,
      pct: (clamped * 100).toFixed(1),
      formatted: clamped.toFixed(2),
    };
  })
);

function rowState(idx) {
  if (!props.scores.length) return "";
  if (props.truthIndex !== null && props.truthIndex !== undefined) {
    if (idx === props.truthIndex) return "is-truth";
    if (idx === bestIndex.value && bestIndex.value !== props.truthIndex) return "is-wrong";
    return "";
  }
  if (idx === bestIndex.value) return "is-predicted";
  return "";
}
</script>
