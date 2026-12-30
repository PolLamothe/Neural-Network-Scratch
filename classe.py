import numpy as np
import scipy.signal


class ActivationFunction():
    @staticmethod
    def function(X):
        return np.asarray(X, dtype=float)

    @staticmethod
    def derivative(X):
        return np.ones_like(np.asarray(X, dtype=float))

    @classmethod
    def backward(cls, Z, output_error):
        return np.asarray(output_error, dtype=float) * cls.derivative(Z)


class Sigmoid(ActivationFunction):
    @staticmethod
    def function(X):
        X = np.clip(np.asarray(X, dtype=float), -600, 600)
        return 1.0 / (1.0 + np.exp(-X))

    @staticmethod
    def derivative(X):
        sigm = Sigmoid.function(X)
        return sigm * (1.0 - sigm)


class Softmax(ActivationFunction):
    @staticmethod
    def function(X):
        X = np.asarray(X, dtype=float)
        shifted = X - np.max(X, axis=-1, keepdims=True)
        exps = np.exp(shifted)
        return exps / np.sum(exps, axis=-1, keepdims=True)

    @staticmethod
    def derivative(X):
        s = Softmax.function(X)
        eye = np.eye(s.shape[-1])
        return s[..., :, np.newaxis] * (eye - s[..., np.newaxis, :])

    @classmethod
    def backward(cls, Z, output_error):
        s = cls.function(Z)
        output_error = np.asarray(output_error, dtype=float)
        dot = np.sum(output_error * s, axis=-1, keepdims=True)
        return s * (output_error - dot)


class Tanh(ActivationFunction):
    @staticmethod
    def function(X):
        X = np.clip(np.asarray(X, dtype=float), -600, 600)
        return np.tanh(X)

    @staticmethod
    def derivative(X):
        return 1.0 - (Tanh.function(X) ** 2)


class Relu(ActivationFunction):
    @staticmethod
    def function(X):
        return np.maximum(np.asarray(X, dtype=float), 0.0)

    @staticmethod
    def derivative(X):
        return (np.asarray(X, dtype=float) > 0.0).astype(float)


class Layer():
    def __init__(self):
        self.training = True

    def forward(self, X):
        raise NotImplementedError

    def backward(self, error):
        raise NotImplementedError

    def turnOffTraining(self):
        self.training = False

    def turnOnTraining(self):
        self.training = True


class NN():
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


class FullyConnectedLayer(Layer):
    def __init__(
        self,
        input_size: int,
        output_size: int,
        activation,
        learningRate: float = 1,
        batch_size: int = 1,
        parents: list = None,
        grad_clip: float | None = 1.0,
    ):
        super().__init__()
        self.input_size = input_size
        self.output_size = output_size
        self.activation = activation
        self.learningRate = learningRate
        self.batch_size = batch_size
        self.grad_clip = grad_clip

        if parents is None:
            self.W = np.random.randn(output_size, input_size) * np.sqrt(2. / (input_size + output_size))
            self.B = np.random.uniform(low=-1, high=1, size=(output_size,))
        else:
            self.W = (parents[0].W + parents[1].W) / 2
            self.B = (parents[0].B + parents[1].B) / 2

    def forward(self, this_input: np.ndarray) -> np.ndarray:
        self.X = np.asarray(this_input, dtype=float)
        self.Z = np.dot(self.X, self.W.T) + self.B
        self.Y = self.activation.function(self.Z)
        return self.Y

    def backward(self, output_error: np.ndarray) -> np.ndarray:
        delta = self.activation.backward(self.Z, np.asarray(output_error, dtype=float))

        X_2d = np.atleast_2d(self.X)
        delta_2d = np.atleast_2d(delta)
        batch_n = X_2d.shape[0]

        grad_W = (delta_2d.T @ X_2d) / batch_n
        grad_B = np.mean(delta_2d, axis=0)

        input_error = np.dot(delta, self.W)

        grad_clip = getattr(self, "grad_clip", None)
        if grad_clip is not None:
            np.clip(grad_W, -grad_clip, grad_clip, out=grad_W)
            np.clip(grad_B, -grad_clip, grad_clip, out=grad_B)

        self.W += self.learningRate * grad_W
        self.B += self.learningRate * grad_B

        return input_error


class ConvolutionalLayer(Layer):
    def __init__(
        self,
        input_size: int,
        output_size: int,
        kernel_size: int,
        kernel_number: int,
        activation: ActivationFunction,
        depth: int = 1,
        learning_rate: float = 1,
        batch_size: int = 1,
    ):
        super().__init__()
        self.input_size = input_size
        self.depth = depth
        self.kernel_size = kernel_size
        self.kernel_number = kernel_number
        self.selection_size = self.input_size - self.kernel_size + 1
        self.learning_rate = learning_rate
        self.activation = activation
        self.output_size = output_size
        self.batch_size = batch_size

        self.P = self.output_size - self.selection_size
        if self.P < 0 or self.P % 2 != 0:
            raise ValueError("This padding isn't supported")

        self.B = np.random.randn(self.kernel_number) * np.sqrt(2.0 / self.kernel_number)
        self.K = np.random.normal(
            0.0,
            np.sqrt(2.0 / (self.kernel_size ** 2 * self.depth)),
            (self.kernel_number, self.depth, self.kernel_size, self.kernel_size),
        )

    def forward(self, this_input: np.ndarray) -> np.ndarray:
        self.X = np.asarray(this_input, dtype=float)
        batch_n = self.X.shape[0]
        pre_activation = np.zeros((batch_n, self.kernel_number, self.selection_size, self.selection_size))

        for x in range(batch_n):
            for i in range(self.kernel_number):
                somme = np.full((self.selection_size, self.selection_size), self.B[i], dtype=float)
                for j in range(self.depth):
                    somme += scipy.signal.correlate2d(self.X[x, j], self.K[i, j], mode="valid")
                pre_activation[x, i] = somme

        self.Z = pre_activation
        activated = self.activation.function(self.Z)

        if self.P != 0:
            pad = self.P // 2
            self.Y = np.pad(
                activated,
                pad_width=((0, 0), (0, 0), (pad, pad), (pad, pad)),
                mode="constant",
                constant_values=0.0,
            )
        else:
            self.Y = activated

        return self.Y

    def backward(self, error: np.ndarray) -> np.ndarray:
        self.error = np.asarray(error, dtype=float)
        if self.P != 0:
            pad = self.P // 2
            error_unpadded = self.error[:, :, pad:-pad, pad:-pad]
        else:
            error_unpadded = self.error

        delta = self.activation.backward(self.Z, error_unpadded)

        batch_n = self.X.shape[0]
        kernels_gradient = np.zeros_like(self.K)
        bias_gradient = np.zeros_like(self.B)

        for x in range(batch_n):
            for j in range(self.kernel_number):
                for i in range(self.depth):
                    kernels_gradient[j, i] += scipy.signal.correlate2d(
                        self.X[x, i], delta[x, j], mode="valid"
                    )
                bias_gradient[j] += np.sum(delta[x, j])

        input_error = np.zeros_like(self.X)
        for x in range(batch_n):
            for i in range(self.depth):
                temp = np.zeros((self.input_size, self.input_size), dtype=float)
                for j in range(self.kernel_number):
                    temp += scipy.signal.convolve2d(delta[x, j], self.K[j, i], mode="full")
                input_error[x, i] = temp

        self.K += kernels_gradient * (self.learning_rate / batch_n)
        self.B += bias_gradient * (self.learning_rate / batch_n)

        return input_error


class PoolingLayer(Layer):
    def __init__(self, input_size: int, output_size: int, max_pooling: bool = True, depth: int = 1, batch_size: int = 1):
        super().__init__()
        self.input_size = input_size
        self.output_size = output_size
        self.max_pooling = max_pooling
        self.depth = depth
        self.batch_size = batch_size
        if self.input_size % self.output_size != 0:
            raise ValueError("The size of the layer is not valid")
        self.selection_size = self.input_size // self.output_size

    def forward(self, this_input: np.ndarray) -> np.ndarray:
        self.X = np.array(this_input, dtype=float, copy=True)
        batch_n = self.X.shape[0]
        s = self.selection_size
        self.Y = np.zeros((batch_n, self.depth, self.output_size, self.output_size), dtype=float)
        for batch in range(batch_n):
            for i in range(self.depth):
                for j in range(self.output_size):
                    for x in range(self.output_size):
                        region = self.X[batch, i, j * s:(j + 1) * s, x * s:(x + 1) * s]
                        if self.max_pooling:
                            self.Y[batch, i, j, x] = np.max(region)
                        else:
                            self.Y[batch, i, j, x] = np.mean(region)
        return self.Y

    def backward(self, error: np.ndarray) -> np.ndarray:
        error = np.asarray(error, dtype=float)
        s = self.selection_size
        result = np.zeros_like(self.X)
        for batch in range(error.shape[0]):
            for i in range(self.depth):
                for j in range(0, self.input_size, s):
                    for x in range(0, self.input_size, s):
                        region = self.X[batch, i, j:j + s, x:x + s]
                        err_val = error[batch, i, j // s, x // s]
                        if self.max_pooling:
                            max_index = np.unravel_index(region.argmax(), region.shape)
                            result[batch, i, j + max_index[0], x + max_index[1]] = err_val
                        else:
                            result[batch, i, j:j + s, x:x + s] += err_val / (s ** 2)
        return result


class FlateningLayer(Layer):
    def __init__(self, input_size: int, input_depth: int, batch_size: int = 1):
        super().__init__()
        self.input_size = input_size
        self.input_depth = input_depth
        self.batch_size = batch_size

    def forward(self, this_input: np.ndarray) -> np.ndarray:
        arr = np.asarray(this_input, dtype=float)
        return arr.reshape(arr.shape[0], -1)

    def backward(self, this_error: np.ndarray) -> np.ndarray:
        err = np.asarray(this_error, dtype=float)
        return err.reshape(err.shape[0], self.input_depth, self.input_size, self.input_size)


class BatchNormalization(Layer):
    def __init__(self, learning_rate: float, momentum: float = 0.9, epsilon: float = 1e-9):
        super().__init__()
        self.gamma = None
        self.beta = None
        self.epsilon = epsilon
        self.learning_rate = learning_rate
        self.momentum = momentum
        self.means = None
        self.vars = None

    def _init_params(self, X: np.ndarray):
        if X.ndim == 4:
            shape = (1, X.shape[1], 1, 1)
        elif X.ndim == 2:
            shape = (1, X.shape[1])
        else:
            raise ValueError(f"Unsupported input ndim for BatchNormalization: {X.ndim}")
        self.gamma = np.ones(shape, dtype=float)
        self.beta = np.zeros(shape, dtype=float)
        self.means = np.zeros(shape, dtype=float)
        self.vars = np.ones(shape, dtype=float)

    def forward(self, X: np.ndarray) -> np.ndarray:
        self.X = np.asarray(X, dtype=float)
        if self.gamma is None:
            self._init_params(self.X)

        axes = (0, 2, 3) if self.X.ndim == 4 else (0,)

        if getattr(self, "training", True):
            self.batch_mean = np.mean(self.X, axis=axes, keepdims=True)
            self.batch_var = np.var(self.X, axis=axes, keepdims=True)
            self.x_hat = (self.X - self.batch_mean) / np.sqrt(self.batch_var + self.epsilon)
            self.means = self.momentum * self.means + (1.0 - self.momentum) * self.batch_mean
            self.vars = self.momentum * self.vars + (1.0 - self.momentum) * self.batch_var
        else:
            self.x_hat = (self.X - self.means) / np.sqrt(self.vars + self.epsilon)

        self.Y = self.gamma * self.x_hat + self.beta
        return self.Y

    def backward(self, error: np.ndarray) -> np.ndarray:
        error = np.asarray(error, dtype=float)
        batch_n = error.shape[0]
        axes = (0, 2, 3) if error.ndim == 4 else (0,)

        if getattr(self, "training", True):
            std_inv = 1.0 / np.sqrt(self.batch_var + self.epsilon)
            error_mean = np.mean(error, axis=axes, keepdims=True)
            error_xhat_mean = np.mean(error * self.x_hat, axis=axes, keepdims=True)
            dX = self.gamma * std_inv * (error - error_mean - self.x_hat * error_xhat_mean)
        else:
            dX = self.gamma * error / np.sqrt(self.vars + self.epsilon)

        dGamma = np.sum(error * self.x_hat, axis=axes, keepdims=True) / batch_n
        dBeta = np.sum(error, axis=axes, keepdims=True) / batch_n

        self.gamma = self.gamma + self.learning_rate * dGamma
        self.beta = self.beta + self.learning_rate * dBeta

        return dX


class Dropout(Layer):
    def __init__(self, p: float):
        super().__init__()
        if not 0.0 <= p < 1.0:
            raise ValueError("Dropout probability p must be in [0, 1)")
        self.p = p

    def forward(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        if not getattr(self, "training", True) or self.p == 0.0:
            return X
        keep_prob = 1.0 - self.p
        self.mask = (np.random.rand(*X.shape) >= self.p).astype(float) / keep_prob
        self.Y = X * self.mask
        return self.Y

    def backward(self, error: np.ndarray) -> np.ndarray:
        error = np.asarray(error, dtype=float)
        if not getattr(self, "training", True) or self.p == 0.0:
            return error
        return error * self.mask


class SplitLayer(Layer):
    def __init__(self, network1: NN | Layer, lambda1: float, network2: NN | Layer, lambda2: float):
        super().__init__()
        self.network1 = network1
        self.lambda1 = lambda1
        self.network2 = network2
        self.lambda2 = lambda2

    def forward(self, X: np.ndarray) -> list[np.ndarray]:
        return [self.network1.forward(X), self.network2.forward(X)]

    def backward(self, error: list[np.ndarray]) -> np.ndarray:
        err1 = np.asarray(error[0], dtype=float) * self.lambda1
        err2 = np.asarray(error[1], dtype=float) * self.lambda2
        return self.network1.backward(err1) + self.network2.backward(err2)

    def turnOffTraining(self):
        super().turnOffTraining()
        self.network1.turnOffTraining()
        self.network2.turnOffTraining()

    def turnOnTraining(self):
        super().turnOnTraining()
        self.network1.turnOnTraining()
        self.network2.turnOnTraining()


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
