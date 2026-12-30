# Web Demo (Flask)

Local Flask web application showcasing the trained models from `examples/` in an interactive browser interface.

## Demos Included

* **MNIST Digit Recognition (MLP)** (`/numberDetection/simple`) — Displays random MNIST test digits and the MLP's per-class confidence scores.
* **MNIST Digit Recognition (CNN)** (`/numberDetection/convolution`) — Displays predictions alongside the first convolutional layer's feature maps.
* **Snake AI** (`/snake`) — Replays a full game played by the best saved Snake model in `examples/snake/model/`.
* **Vehicle Classification** (`/vehiculeDetection`) — Samples a test image (airplane, ship, or car) and displays the CNN's class probabilities.

## Prerequisites

1. Install the web and vision dependencies from the repository root:
   ```bash
   pip install -e ".[web,vision]"
   ```
2. Each demo expects its corresponding trained `.pkl` checkpoint (and test images for the vehicle classifier) to be present locally in `examples/<project>/`, since model weights and datasets are gitignored.

## Usage

Run from the repository root:

```bash
python3 web/server.py
```

Then open [http://127.0.0.1:5000](http://127.0.0.1:5000) in your browser.
