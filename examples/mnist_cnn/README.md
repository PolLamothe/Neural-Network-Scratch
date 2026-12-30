# MNIST Digit Recognition (CNN)

![illustration](../../web/static/images/number.png)

A convolutional neural network (`CNN`) trained from scratch on MNIST handwritten digits ($28 \times 28$ grayscale images), also exposing the first convolutional layer's feature maps for the web demo.

## Architecture & Training Setup

```text
Input (1 × 28 × 28)
 -> Conv2D (3×3, 4 filters, ReLU, same)  -> BatchNorm -> MaxPool (28 -> 14)
 -> Conv2D (3×3, 8 filters, ReLU, same)  -> BatchNorm -> MaxPool (14 -> 7)
 -> Conv2D (3×3, 16 filters, ReLU, valid)-> BatchNorm -> Flatten (16 × 5 × 5 = 400)
 -> FullyConnected (400 -> 128, Tanh)    -> Dropout (0.2)
 -> FullyConnected (128 -> 10, Sigmoid)
```

* **Hyperparameters**: `learning_rate = 0.1`, `batch_size = 64`
* **Dataset**: First 7,000 samples of the MNIST training split, evaluated on the full 10,000-image test set.
* **Verified result**: **94%** test accuracy on the 10,000-image MNIST test set (~5 min 37 s training on CPU).

## Files

| File | Role |
| :--- | :--- |
| [`numberDetection.py`](numberDetection.py) | CLI script to train, save, and evaluate the CNN model |
| [`numberDetectionTools.py`](numberDetectionTools.py) | MNIST loading, CNN definition, and cached inference (predictions + first-layer activations) |

## Usage

Run from `examples/mnist_cnn/`:

```bash
# Show CLI options
python3 numberDetection.py -c

# Train from scratch and save the model to ./numberDetection.pkl
python3 numberDetection.py -s

# Evaluate an already saved model on the MNIST test set
python3 numberDetection.py -l
```
