from functools import lru_cache
from pathlib import Path
import random
import pickle
import sys
import urllib.request

_ROOT_DIR = Path(__file__).resolve().parents[2]
if str(_ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(_ROOT_DIR))

from classe import *
import os
import numpy as np

MNIST_URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"
MNIST_CACHE = Path.home() / ".keras" / "datasets" / "mnist.npz"


def _load_mnist():
    if not MNIST_CACHE.is_file():
        MNIST_CACHE.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(MNIST_URL, MNIST_CACHE)
    with np.load(MNIST_CACHE, allow_pickle=True) as data:
        return (data["x_train"], data["y_train"]), (data["x_test"], data["y_test"])


# Load MNIST from local ~/.keras cache (downloading mnist.npz if missing)
(x_train, y_train), (x_test, y_test) = _load_mnist()
x_train = x_train[0:7000]
y_train = y_train[0:7000]

x_train = x_train.astype('float32')
x_train /= 255

x_test = x_test.astype('float32')
x_test /= 255

KERNELS_SIZE = [3,3,3]

KERNELS_NUMBER = [4,8,16]

LEARNING_RATE = 0.1

BATCH_SIZE = 64

def getNetwork() -> CNN:
    return CNN([
        ConvolutionalLayer(28,28,KERNELS_SIZE[0],KERNELS_NUMBER[0],learning_rate=LEARNING_RATE,activation=Relu,batch_size=BATCH_SIZE),
        BatchNormalization(learning_rate=LEARNING_RATE),
        PoolingLayer(28,14,depth=KERNELS_NUMBER[0],batch_size=BATCH_SIZE),
        ConvolutionalLayer(14,14,KERNELS_SIZE[1],KERNELS_NUMBER[1],depth=KERNELS_NUMBER[0],learning_rate=LEARNING_RATE,activation=Relu,batch_size=BATCH_SIZE),
        BatchNormalization(learning_rate=LEARNING_RATE),
        PoolingLayer(14,7,depth=KERNELS_NUMBER[1],batch_size=BATCH_SIZE),
        ConvolutionalLayer(7,5,KERNELS_SIZE[2],KERNELS_NUMBER[2],depth=KERNELS_NUMBER[1],learning_rate=LEARNING_RATE,activation=Relu,batch_size=BATCH_SIZE),
        BatchNormalization(learning_rate=LEARNING_RATE),
        FlateningLayer(5,KERNELS_NUMBER[-1],batch_size=BATCH_SIZE),
        FullyConnectedLayer(5**2*KERNELS_NUMBER[-1],128,Tanh,learningRate=LEARNING_RATE,batch_size=BATCH_SIZE),
        Dropout(0.2),
        FullyConnectedLayer(128,10,Sigmoid,learningRate=LEARNING_RATE,batch_size=BATCH_SIZE),
    ],batch_size=BATCH_SIZE)

@lru_cache(maxsize=1)
def getTrainedNetwork() -> CNN:
    with open(os.path.dirname(os.path.realpath(__file__))+"/numberDetection.pkl", "rb") as file:
        network = pickle.load(file)
        network.turnOffTraining()
        return network

def getTestData() -> dict[np.array]:
    choice = random.randint(0,len(x_test)-1)
    return dict({"data":x_test[choice].tolist(),"rightAnswer":y_test[choice].tolist()})

def getNetworkAnswer(input : np.array) -> dict[list[float]]:
    network = getTrainedNetwork()
    return {
        "answer":network.forward(np.array([input]))[0],
        "convolution":network.layers[0].forward(np.array([input]))[0]
        }