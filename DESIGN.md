# DESIGN.md — Neural Network Scratch Web Interface

Source of truth for the visual direction, spatial grammar, and craft standards of the `web/` Vue 3 + Flask application.

---

## 1. Purpose & Audience
- **Project**: Live interactive laboratory showcasing neural networks built from scratch in pure NumPy (`src/neural_network_scratch/`), without high-level ML frameworks for training or inference.
- **Models exposed**:
  1. **MNIST MLP** (`784 → 100 → 10`, verified **92%** test accuracy)
  2. **MNIST CNN** (`3× Conv2D + BatchNorm + MaxPool → 128 → 10`, verified **94%** test accuracy + live Layer-1 feature maps)
  3. **Vehicle RGB CNN** (`4× Conv2D on 64×64 RGB → 256 → 3`, verified **77%** 3-class test accuracy + live photo upload)
  4. **Snake AI** (`30 → 30 → 4` on 5×5 grid, verified **23.33 / 25** average length over 500 games, archived)
  5. **Live 2D Backprop Lab** (`2 → 8 (Tanh) → 1 (Sigmoid)` trained in real time on XOR / Circle / Linear + custom clicked points)
- **Truthfulness rule**: Only verified benchmark metrics and real server-computed activations/latencies. Zero invented statistics or marketing fluff.

---

## 2. Art Direction — Technical Lab Monograph (5-Layer Lock)
1. **Human intent**: Feel like an authoritative, tactile computational monograph (inspired by *Distill.pub*, Swiss mathematical notebooks, and Braun laboratory instruments) where the mathematics and live tensors are the hero — never a dark-neon SaaS template.
2. **Visual territory (palette & typography)**:
   - **Ground (mineral paper)**: `#F3F1EA`
   - **Secondary recessed surface**: `#EAE7DE`
   - **Hairlines & structural rules**: `#CFCBC0` (strong rule: `#141518`)
   - **Primary ink**: `#141518`
   - **Muted ink (WCAG AA+ >= 4.5:1)**: `#57554E`
   - **High-polarity obsidian instrument wells**: `#111215` (housing dark-ground specimens: MNIST drawing canvas, Conv2D feature maps, Vehicle image frame, Snake grid)
   - **Single primary accent (engineering cobalt)**: `#1A4BFF` (hover `#1239C8`, soft tint `rgba(26, 75, 255, 0.10)`)
   - **Semantic states strictly reserved for data**:
     - Correct / Victory: `#157347` (on light) / `#22C55E` (on obsidian)
     - Wrong / Collision / Food: `#C82829` (on light) / `#EF4444` (on obsidian)
   - **Typography (strictly 2 families, 3 body scale steps)**:
     - Display & section headings: `Newsreader` (optical serif, tight tracking `-0.025em`)
     - UI, body, labels & `tabular-nums` data: `IBM Plex Sans` (`400`, `500`, `600`, `700`) — no 3rd decorative monospace font.
     - Body scale steps: `--text-sm: 0.875rem (14px)`, `--text-base: 1rem (16px)`, `--text-lg: 1.25rem (20px)`. Masthead brand & primary `<h1>` sit outside the 3 body steps.
3. **Spatial composition**:
   - Single-line top navigation bar separated by a crisp `1px` rule (strong brand wordmark on the left, plain text nav links with cobalt active underline on the right, no pill clutter).
   - **Overview**: Immediate asymmetric `5fr / 7fr` split below a sharp masthead — typographic index of the 4 models with aligned `tabular-nums` benchmarks on the left (open hairline rows, zero card boxes), paired with the live **2D Backprop & Decision Boundary Lab** on the right.
   - **Model workbenches**: Open two-column layout (`minmax(300px, 420px) / 1fr`) separated by whitespace and `1px` structural dividers — obsidian specimen well on the left, editorial activation figures on the right.
4. **Materiality & light**:
   - 100% matte paper + crisp obsidian wells. Zero `backdrop-filter: blur()`, zero ambient glow blobs, zero drop-shadow card cages, sharp concentric radii (`4px` inner / `8px` outer).
5. **Functional signature moments (Anti-Gadget Gate)**:
   - **MNIST Compare Mode**: Run the exact same hand-drawn digit through both the pure-NumPy MLP and CNN side-by-side, displaying real server-measured inference latency (ms), the normalized `28×28` input tensor, and live Layer-1 Conv2D feature maps.
   - **Live 2D Decision Boundary Lab**: Real `2 → 6 → 1` Tanh/Sigmoid network running the same MSE + SGD backpropagation equations as `src/neural_network_scratch/`, rendering a real-time 2D probability heatmap, `y = 0.5` contour, MSE loss curve, and clickable custom points (with automatic idle sleep on convergence and `IntersectionObserver` pausing).

---

## 3. Hard Anti-Slop Ban List
- Zero eyebrow kickers (`ALL CAPS` micro-labels above headings).
- Zero decorative non-interactive badges, pill chips, or category tags (express metrics and status through clean typographic hierarchy and `tabular-nums`).
- Zero decorative numbering (`01 / 02 / 03`), pulsing `LIVE` dots, or nested card-in-card cages.
- Zero `transition: all`, zero idle infinite `rAF` loops, zero em-dashes in generated UI copy.
- Mobile (`390px`) must have `0` horizontal overflow (`scrollWidth <= innerWidth`) and full touch support on canvas drawing.
