# Web Demo (Vue 3 + Vite + Flask)

Interactive web laboratory showcasing the trained pure-NumPy models from `examples/`. Built as a **Vue 3 + Vite** single-page application compiled into `web/dist/` and served directly by Flask (`web/server.py`) with subpath-safe relative asset rewriting (works both at `/` locally and behind a reverse-proxy subpath such as `/IA/`).

## Demos Included

* **Overview** (`/`) — Typographic index of all trained models paired with a **Live 2D Backprop Lab** (`2 → 6 → 1` Tanh/Sigmoid + SGD) displaying a real-time decision boundary heatmap, `y = 0.5` iso-contour, MSE loss curve, presets (XOR, Circle, Linear), and click-to-add data points.
* **MNIST Workbench** (`/numberDetection/simple`, `/numberDetection/convolution`, `/numberDetection/compare`) — Draw a digit on a touch/mouse canvas (with live MNIST bounding-box and center-of-mass normalization) or sample the MNIST test set. Run the MLP (`92%`), CNN (`94%`), or **Compare both** side-by-side with server-measured NumPy inference latency and live Layer-1 Conv2D feature maps.
* **Vehicle Classifier** (`/vehiculeDetection`) — Sample test images (`airplanes`, `ships`, `cars`) or upload/drag-and-drop your own photo (JPEG/PNG/WebP, max 5 MB) for live 64×64 RGB CNN inference.
* **Snake AI Replay** (`/snake`) — Frame-by-frame replay of full 5×5 games played by the archived Snake model (`examples/snake/model/`) with keyboard shortcuts, timeline scrubbing, and step-interval control.

## Running in Production / Locally

The prebuilt bundle lives in `web/dist/`, so Node.js is **not** required to run the server (including on a Raspberry Pi):

```bash
pip install -e ".[web,vision]"
python3 web/server.py
```

Open [http://127.0.0.1:5000](http://127.0.0.1:5000).

## Frontend Development (HMR)

To develop the Vue frontend with Vite hot reload:

```bash
# Terminal 1: Flask API
python3 web/server.py

# Terminal 2: Vite dev server (proxies API routes to :5000)
cd web/frontend
npm install
npm run dev
```

Rebuild the production bundle served by Flask:

```bash
cd web/frontend && npm run build
```
