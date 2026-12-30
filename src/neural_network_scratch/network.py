import numpy as np

from .activations import ActivationFunction
from .layers import Dropout, FullyConnectedLayer, Layer


class NN:
    def __init__(self, layers: list[Layer], batch_size: int = 1):
        self.training = True
        self.layers = layers
        self.batch_size = batch_size

    def forward(self, this_input: np.ndarray) -> np.ndarray:
        result = this_input
        training = getattr(self, "training", True)
        for layer in self.layers:
            if not training and isinstance(layer, Dropout):
                continue
            result = layer.forward(result)
        return result

    def backward(self, output_error: np.ndarray) -> np.ndarray:
        error = output_error
        training = getattr(self, "training", True)
        for layer in reversed(self.layers):
            if not training and isinstance(layer, Dropout):
                continue
            error = np.asarray(layer.backward(error))
        return error

    def turnOffTraining(self):
        self.training = False
        for layer in self.layers:
            layer.turnOffTraining()

    def turnOnTraining(self):
        self.training = True
        for layer in self.layers:
            layer.turnOnTraining()


class FNN(NN):
    def __init__(
        self,
        neuroneNumber: list[int],
        learningRate: float = 1,
        neuroneActivation: list[ActivationFunction] = None,
        batch_size: int = 1,
        parents: list = None,
    ) -> None:
        if neuroneActivation is None or len(neuroneActivation) < len(neuroneNumber) - 1:
            raise ValueError("You forgot to provide the activation function for a layer")

        layers: list[FullyConnectedLayer] = []
        for i in range(1, len(neuroneNumber)):
            layer_parents = (
                [parents[0].layers[i - 1], parents[1].layers[i - 1]]
                if parents is not None
                else None
            )
            layers.append(
                FullyConnectedLayer(
                    neuroneNumber[i - 1],
                    neuroneNumber[i],
                    neuroneActivation[i - 1],
                    learningRate,
                    batch_size=batch_size,
                    parents=layer_parents,
                )
            )
        super().__init__(layers, batch_size)


class CNN(NN):
    def __init__(self, layers: list[Layer], batch_size: int = 1):
        super().__init__(layers, batch_size)


class Network(NN):
    def __init__(self, layers: list[Layer | NN], batch_size: int = 1):
        super().__init__(layers, batch_size)
