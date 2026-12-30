<template>
  <section class="overview-mast">
    <h1 class="hero-h1">Neural networks from first principles</h1>
    <p class="prose">
      Every dense layer, convolution, batch normalization, pooling pass, and backpropagation step running behind these live instruments is implemented in pure <strong>NumPy</strong>.
    </p>
  </section>

  <section class="overview-grid" aria-label="Models index and live 2D backpropagation lab">
    <div>
      <h2 class="section-h2" style="margin-bottom: 14px;">Trained models</h2>
      <div class="index-list">
        <RouterLink to="/numberDetection/convolution" class="index-row">
          <span class="index-row-title">MNIST Digit CNN</span>
          <span class="index-row-metric">94% test</span>
          <p class="index-row-desc">
            Three Conv2D, BatchNorm, and MaxPool blocks feeding a 128-unit hidden layer. Draw a digit, compare against the MLP, and inspect Layer-1 feature maps.
          </p>
          <div class="index-row-foot">
            <span>28x28 grayscale, 4 / 8 / 16 filters</span>
            <span class="index-row-action">Open lab →</span>
          </div>
        </RouterLink>

        <RouterLink to="/numberDetection/simple" class="index-row">
          <span class="index-row-title">MNIST Digit MLP</span>
          <span class="index-row-metric">92% test</span>
          <p class="index-row-desc">
            Fully connected 784 to 100 (Tanh) to 10 (Sigmoid) baseline trained on MNIST. Available standalone or side-by-side with the CNN.
          </p>
          <div class="index-row-foot">
            <span>784 inputs, single hidden layer</span>
            <span class="index-row-action">Open lab →</span>
          </div>
        </RouterLink>

        <RouterLink to="/vehiculeDetection" class="index-row">
          <span class="index-row-title">Vehicle RGB CNN</span>
          <span class="index-row-metric">77% 3-class</span>
          <p class="index-row-desc">
            Four convolutional blocks over 64x64 RGB images classifying airplanes, ships, and cars. Test against the evaluation set or upload your own photo.
          </p>
          <div class="index-row-foot">
            <span>64x64 RGB, 16 / 32 / 64 / 128 filters</span>
            <span class="index-row-action">Classify image →</span>
          </div>
        </RouterLink>

        <RouterLink to="/snake" class="index-row">
          <span class="index-row-title">Snake AI Replay</span>
          <span class="index-row-metric">23.33 / 25 avg</span>
          <p class="index-row-desc">
            Archived hybrid evolutionary and backpropagation agent evaluated over 500 games on a 5x5 board. Step through every move or scrub the full game.
          </p>
          <div class="index-row-foot">
            <span>30 to 30 to 4 FNN, archived experiment</span>
            <span class="index-row-action">Watch replay →</span>
          </div>
        </RouterLink>
      </div>
    </div>

    <DecisionBoundaryLab />
  </section>
</template>

<script setup>
import DecisionBoundaryLab from "../components/DecisionBoundaryLab.vue";
</script>
