<template>
  <header class="site-nav">
    <div class="site-nav-inner">
      <RouterLink class="masthead-brand" to="/" @click="menuOpen = false">
        Neural Network Scratch
      </RouterLink>

      <nav class="nav-links" aria-label="Main navigation">
        <RouterLink to="/" class="nav-link" :class="{ active: route.name === 'overview' }">
          Overview
        </RouterLink>
        <RouterLink
          to="/numberDetection/convolution"
          class="nav-link"
          :class="{ active: isMnistRoute }"
        >
          MNIST Lab
        </RouterLink>
        <RouterLink
          to="/vehiculeDetection"
          class="nav-link"
          :class="{ active: route.name === 'vehicle' }"
        >
          Vehicles
        </RouterLink>
        <RouterLink to="/snake" class="nav-link" :class="{ active: route.name === 'snake' }">
          Snake AI
        </RouterLink>
        <a
          href="https://github.com/PolLamothe/Neural-Network-Scratch"
          target="_blank"
          rel="noopener noreferrer"
          class="nav-link nav-ext"
        >
          GitHub ↗
        </a>
      </nav>

      <button
        type="button"
        class="menu-btn"
        :aria-expanded="menuOpen"
        aria-label="Toggle navigation menu"
        @click="menuOpen = !menuOpen"
      >
        {{ menuOpen ? "Close" : "Menu" }}
      </button>
    </div>

    <nav class="mobile-drawer" :class="{ open: menuOpen }" aria-label="Mobile navigation">
      <RouterLink to="/" :class="{ active: route.name === 'overview' }" @click="menuOpen = false">
        Overview
      </RouterLink>
      <RouterLink
        to="/numberDetection/convolution"
        :class="{ active: isMnistRoute }"
        @click="menuOpen = false"
      >
        MNIST Lab (MLP / CNN / Compare)
      </RouterLink>
      <RouterLink
        to="/vehiculeDetection"
        :class="{ active: route.name === 'vehicle' }"
        @click="menuOpen = false"
      >
        Vehicle Classification
      </RouterLink>
      <RouterLink to="/snake" :class="{ active: route.name === 'snake' }" @click="menuOpen = false">
        Snake AI Replay
      </RouterLink>
      <a
        href="https://github.com/PolLamothe/Neural-Network-Scratch"
        target="_blank"
        rel="noopener noreferrer"
      >
        GitHub ↗
      </a>
    </nav>
  </header>

  <main class="page-shell">
    <RouterView />
  </main>

  <footer class="site-footer">
    <div class="site-footer-inner">
      <span>Pure NumPy engine by Pol Lamothe. Zero high-level ML frameworks at runtime.</span>
      <a
        href="https://github.com/PolLamothe/Neural-Network-Scratch"
        target="_blank"
        rel="noopener noreferrer"
      >
        PolLamothe/Neural-Network-Scratch
      </a>
    </div>
  </footer>
</template>

<script setup>
import { computed, ref, watch } from "vue";
import { useRoute } from "vue-router";

const route = useRoute();
const menuOpen = ref(false);

const isMnistRoute = computed(() =>
  ["mnist-simple", "mnist-convolution", "mnist-compare"].includes(route.name)
);

watch(
  () => route.fullPath,
  () => {
    menuOpen.value = false;
  }
);
</script>
