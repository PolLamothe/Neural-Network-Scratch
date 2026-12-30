export function getAppBase() {
  if (typeof window === "undefined") return "/";
  const injected = window.__APP_ROOT__;
  if (injected) {
    try {
      const resolved = new URL(injected, window.location.href).pathname;
      return resolved.endsWith("/") ? resolved : `${resolved}/`;
    } catch {
      return "/";
    }
  }
  return "/";
}

export function apiUrl(path) {
  const base = getAppBase();
  const clean = path.startsWith("/") ? path.slice(1) : path;
  return `${base}${clean}`;
}
