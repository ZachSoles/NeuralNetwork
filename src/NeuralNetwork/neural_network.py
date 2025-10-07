from enum import Enum
from threading import activeCount
import numpy as np


class Activation(Enum):
    ReLU = 1
    SIGMOID = 2
    TANH = 3


class Layer:
    def __init__(
        self,
        inputs: int,
        outputs: int,
    ) -> None:
        self.weights: np.ndarray = np.random.randn(inputs, outputs)
        self.bias: np.ndarray = np.random.randn(outputs)
        self.z: np.ndarray = np.ndarray([])
        self.a: np.ndarray = np.ndarray([])

    def forward(self, inputs: np.ndarray, activation: Activation) -> np.ndarray:
        # Linear step
        self.z = np.dot(inputs, self.weights) + self.bias

        # Activation step
        if activation == Activation.ReLU:
            self.a = self.relu_activation(self.z)
        elif activation == Activation.TANH:
            self.a = self.tanh_activation(self.z)
        else:
            self.a = self.sigmoid_activation(self.z)

        return self.a

    def relu_activation(self, vector: np.ndarray) -> np.ndarray:
        return np.maximum(0, vector)

    def sigmoid_activation(self, vector: np.ndarray) -> np.ndarray:
        return 1 / (1 + np.exp(-vector))

    def tanh_activation(self, vector: np.ndarray) -> np.ndarray:
        return np.tanh(vector)


class NeuralNetwork:
    def __init__(
        self, size: list[int], activation: Activation = Activation.SIGMOID
    ) -> None:
        # Define list of layers for each
        self.layers: list[Layer] = []
        for index in range(len(size) - 1):
            self.layers.append(Layer(size[index], size[index + 1]))

    def train(self, data: np.ndarray, labels: np.ndarray):
        pass

    def predict(self):
        pass
