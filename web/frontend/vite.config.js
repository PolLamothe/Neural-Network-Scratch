import { defineConfig } from "vite";
import vue from "@vitejs/plugin-vue";
import { resolve } from "path";

export default defineConfig({
  plugins: [vue()],
  base: "./",
  build: {
    outDir: resolve(__dirname, "../dist"),
    emptyOutDir: true,
  },
  server: {
    port: 5173,
    proxy: {
      "/numberDetection": "http://127.0.0.1:5000",
      "/vehiculeDetection": "http://127.0.0.1:5000",
      "/snake": "http://127.0.0.1:5000",
      "/static": "http://127.0.0.1:5000",
    },
  },
});
