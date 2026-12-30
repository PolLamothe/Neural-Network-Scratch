# MNIST Digit Recognition (MLP)

![illustration](../../web/static/images/number.png)

A fully connected neural network (`FNN`) trained from scratch on MNIST handwritten digits ($28 \times 28$ grayscale images).

## Architecture & Training Setup

* **Network**: `784 -> 100 (Tanh) -> 10 (Sigmoid)`
* **Hyperparameters**: `learningRate = 0.1`, `batch_size = 16`
* **Dataset**: First 7,000 samples of the MNIST training split, evaluated on the full 10,000-image test set.
* **Verified result**: **92%** test accuracy on the 10,000-image MNIST test set (~1 min 10 s training on CPU).

## Files

| File | Role |
| :--- | :--- |
| [`numberDetection.py`](numberDetection.py) | CLI script to train, save, and evaluate the MLP model |
| [`numberDetectionTools.py`](numberDetectionTools.py) | MNIST loading, network construction, and cached inference helpers |
| [`UI.py`](UI.py) | Tkinter viewer to inspect MNIST digits alongside predicted class scores |

## Usage

Run from `examples/mnist_mlp/`:

```bash
# Show CLI options
python3 numberDetection.py -c

# Train from scratch and save the model to ./numberDetection.pkl
python3 numberDetection.py -s

# Evaluate an already saved model on the MNIST test set
python3 numberDetection.py -l

# Launch the Tkinter digit viewer
python3 UI.py
```
