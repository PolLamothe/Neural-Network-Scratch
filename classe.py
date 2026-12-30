"""Backwards-compatibility shim re-exporting `neural_network_scratch`.

Allows existing scripts (`import classe`) and `.pkl` checkpoints to keep
working seamlessly while new code can import directly from `neural_network_scratch`.
"""

from pathlib import Path
import sys

_SRC_DIR = str(Path(__file__).resolve().parent / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from neural_network_scratch import (  # noqa: E402, F401
    ActivationFunction,
    BatchNormalization,
    CNN,
    ConvolutionalLayer,
    Dropout,
    FNN,
    FlateningLayer,
    FullyConnectedLayer,
    Layer,
    NN,
    Network,
    PoolingLayer,
    Relu,
    Sigmoid,
    Softmax,
    SplitLayer,
    Tanh,
)
