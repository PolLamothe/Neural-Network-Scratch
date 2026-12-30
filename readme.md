# Neural-Network-Scratch

A neural network engine built from scratch in Python with **NumPy** and **SciPy** (`MLP`, `Conv2D`, `Max/Avg Pooling`, `BatchNormalization`, `Dropout`, `SplitLayer`), accompanied by hands-on projects (MNIST, vehicle classification, Snake AI, and a Flask web UI).

![demo](./assets/demo.png)

---

## Features

* **From-scratch core** ([src/neural_network_scratch](src/neural_network_scratch)) — no deep-learning framework in the training engine itself (`numpy` + `scipy.signal` for 2D convolution/correlation).
* **Layers**: `FullyConnectedLayer`, `ConvolutionalLayer`, `PoolingLayer` (max & average), `FlateningLayer`, `BatchNormalization` (2D & 4D, train/eval running stats), `Dropout` (inverted), `SplitLayer`.
* **Activations**: `Sigmoid`, `Tanh`, `Relu`, `Softmax` (numerically stable, batch-safe Jacobian backward).
* **Verified gradients**: `unittest` suite checking every activation and layer against central finite-difference numerical gradients.

---

## Repository Structure

```text
.
├── src/neural_network_scratch/  # Core library
│   ├── activations.py           # Sigmoid, Tanh, Relu, Softmax
│   ├── layers.py                # FC, Conv2D, Pooling, Flatten, BatchNorm, Dropout, Split
│   └── network.py               # NN, FNN, CNN, Network
├── tests/                       # Finite-difference gradient checks & web security tests
├── classe.py                    # Backwards-compatibility shim for existing scripts & .pkl models
├── numberDetection/             # MNIST MLP classifier + Tkinter UI
├── imageDetection/              # MNIST CNN classifier
├── planeShipCarDetection/       # 3-class CNN (airplanes / ships / cars)
├── snake/                       # Snake AI agent + Tkinter live demo
├── web/                         # Flask web app showcasing the demos
├── pyproject.toml
└── requirements.txt
```

---

## Installation & Quickstart

### Install (editable)

```bash
pip install -e .
# Optional extras for the Flask web UI and vision datasets:
pip install -e ".[web,vision]"
```

### Run the test suite

```bash
python3 -m unittest discover -s tests -v
```

### Minimal example (XOR)

```python
import numpy as np
from neural_network_scratch import FNN, Sigmoid, Tanh

net = FNN([2, 8, 1], learningRate=0.5, neuroneActivation=[Tanh, Sigmoid], batch_size=4)
X = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
Y = np.array([[0.0], [1.0], [1.0], [0.0]])

for _ in range(1500):
    pred = net.forward(X)
    net.backward(Y - pred)

net.turnOffTraining()
print(net.forward(X))
```

---

## Projects & Demos

| Project | Architecture | Directory |
| :--- | :--- | :--- |
| **MNIST Digit Recognition (MLP)** | `784 -> 100 (Tanh) -> 10 (Sigmoid)` | [`numberDetection/`](numberDetection/readme.md) |
| **MNIST Digit Recognition (CNN)** | `3 × (Conv -> BatchNorm -> Pool) -> FC -> Dropout -> FC` | `imageDetection/` |
| **Vehicle Classification** | 4-block CNN (`64×64` RGB -> airplanes / ships / cars) | [`planeShipCarDetection/`](planeShipCarDetection/readme.md) |
| **Snake AI** | Evolutionary / supervised MLP with 4-way board symmetry & zone heuristics | [`snake/`](snake/readme.md) |
| **Web Demo** | Flask server (`python3 web/server.py`, `http://127.0.0.1:5000`) | `web/` |

---

## Mathematical Formulation

In this engine, the error passed to `backward()` is:

```math
e_Y = Y_{\text{target}} - Y_{\text{pred}}
```

This corresponds to gradient ascent on $-L$, updating each parameter $\theta$ via $\theta \leftarrow \theta + \eta \cdot \Delta\theta$.

### Fully Connected Layer

![Fully Connected Layer](./assets/FCL.webp)

**Forward**

```math
Z = X W^\top + b, \qquad Y = f(Z)
```

**Backward**

```math
\delta = e_Y \odot f'(Z)
```

```math
\Delta W = \frac{1}{N} \delta^\top X, \qquad \Delta b = \frac{1}{N} \sum_{n=1}^{N} \delta_n, \qquad e_X = \delta W
```

### 2D Convolutional Layer

![Convolutional Neural Network](./assets/CNN.jpg)

**Forward** (2D cross-correlation $\star$ per input channel $j$ and output filter $i$)

```math
Z_i = b_i + \sum_{j=1}^{C_{\text{in}}} X_j \star K_{i,j}, \qquad Y_i = \operatorname{pad}(f(Z_i))
```

**Backward** (with full 2D convolution $\ast_{\text{full}}$)

```math
\delta_i = \operatorname{unpad}(e_{Y,i}) \odot f'(Z_i)
```

```math
\Delta K_{i,j} = \frac{1}{N} \sum_{n=1}^{N} X_{n,j} \star \delta_{n,i}, \qquad \Delta b_i = \frac{1}{N} \sum_{n,h,w} \delta_{n,i,h,w}
```

```math
e_{X,j} = \sum_{i=1}^{C_{\text{out}}} \delta_i \ast_{\text{full}} K_{i,j}
```

### Batch Normalization

For a batch of $m$ elements per channel ($m = N \cdot H \cdot W$ in 4D, $m = N$ in 2D):

**Forward (training)**

```math
\mu = \frac{1}{m}\sum_{i=1}^{m} x_i, \qquad \sigma^2 = \frac{1}{m}\sum_{i=1}^{m}(x_i - \mu)^2
```

```math
\hat{x}_i = \frac{x_i - \mu}{\sqrt{\sigma^2 + \epsilon}}, \qquad y_i = \gamma \hat{x}_i + \beta
```

Running mean and variance are updated by exponential moving average and used at inference after calling `turnOffTraining()`.

**Backward**

```math
\Delta \gamma = \frac{1}{N}\sum_{i=1}^{m} e_{y,i}\,\hat{x}_i, \qquad \Delta \beta = \frac{1}{N}\sum_{i=1}^{m} e_{y,i}
```

```math
e_{x,i} = \frac{\gamma}{\sqrt{\sigma^2 + \epsilon}} \left(e_{y,i} - \frac{1}{m}\sum_{j=1}^{m} e_{y,j} - \hat{x}_i \cdot \frac{1}{m}\sum_{j=1}^{m} e_{y,j}\,\hat{x}_j\right)
```

### Inverted Dropout

**Forward** (training, drop rate $p \in [0, 1)$)

```math
y = x \odot \frac{m}{1 - p}, \qquad m_i \sim \operatorname{Bernoulli}(1 - p)
```

At inference after calling `turnOffTraining()`, $y = x$.

---

## Sources & References

* *Math behind a Perceptron*: https://www.youtube.com/watch?v=kft1AJ9WVDk&t=551s
* *Neural Network from Scratch in Python*: https://towardsdatascience.com/math-neural-network-from-scratch-in-python-d6da9f29ce65
* *Multi-Layer Perceptron and Backpropagation*: https://medium.com/@sanjay_dutta/multi-layer-perceptron-and-backpropagation-a-deep-dive-8438cc8bcae6
* *Convolutional Neural Network from Scratch*: https://medium.com/latinxinai/convolutional-neural-network-from-scratch-6b1c856e1c07
* *What is a Convolution (3Blue1Brown)*: https://www.youtube.com/watch?v=KuXjwB4LzSA
* *CNN Backpropagation*: https://www.youtube.com/watch?v=Lakz2MoHy6o
* *Batch Normalization Explained Visually*: https://medium.com/towards-data-science/batch-norm-explained-visually-how-it-works-and-why-neural-networks-need-it-b18919692739
