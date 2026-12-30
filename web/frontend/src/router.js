import { createRouter, createWebHistory } from "vue-router";
import { getAppBase } from "./lib/appBase";
import OverviewView from "./views/OverviewView.vue";
import MnistView from "./views/MnistView.vue";
import VehicleView from "./views/VehicleView.vue";
import SnakeView from "./views/SnakeView.vue";

const routes = [
  { path: "/", name: "overview", component: OverviewView },
  {
    path: "/numberDetection/simple",
    name: "mnist-simple",
    component: MnistView,
    props: { initialMode: "simple" },
  },
  {
    path: "/numberDetection/convolution",
    name: "mnist-convolution",
    component: MnistView,
    props: { initialMode: "convolution" },
  },
  {
    path: "/numberDetection/compare",
    name: "mnist-compare",
    component: MnistView,
    props: { initialMode: "compare" },
  },
  { path: "/vehiculeDetection", name: "vehicle", component: VehicleView },
  { path: "/snake", name: "snake", component: SnakeView },
  { path: "/:pathMatch(.*)*", redirect: "/" },
];

export const router = createRouter({
  history: createWebHistory(getAppBase()),
  routes,
  scrollBehavior() {
    return { top: 0 };
  },
});
