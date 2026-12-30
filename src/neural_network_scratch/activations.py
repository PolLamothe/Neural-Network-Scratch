import numpy as np


class ActivationFunction:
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
