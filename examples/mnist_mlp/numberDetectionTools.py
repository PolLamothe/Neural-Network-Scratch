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

x_train = x_train.reshape(x_train.shape[0], 1, 28*28)
x_train = x_train.astype('float32')
x_train /= 255

x_test = x_test.astype('float32')
x_test /= 255

def getNetwork() -> FNN:
    return FNN([28*28,100,10],neuroneActivation=[Tanh,Sigmoid],learningRate=0.1,batch_size=16)

@lru_cache(maxsize=1)
def getTrainedNetwork() -> FNN:
    with open(os.path.dirname(os.path.realpath(__file__))+"/numberDetection.pkl", "rb") as file:
        network = pickle.load(file)
        network.turnOffTraining()
        return network

def getTestData() -> dict[np.array]:
    choice = random.randint(0,len(x_test)-1)
    return dict({"data":x_test[choice].tolist(),"rightAnswer":y_test[choice].tolist()})

def getNetworkAnswer(input : np.array) -> list[float]:
    return getTrainedNetwork().forward(np.array([input]))[0]