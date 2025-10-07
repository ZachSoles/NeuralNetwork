# Neural Network Project

This project implements a basic feedforward neural network using NumPy.  It demonstrates the core concepts of a neural network, including layers, forward propagation, and activation functions.

## Project Structure

The project consists of a single Python file: `neural_network.py`.

## Key Components

### `Layer` Class

*   Represents a single layer in the neural network.
*   Stores the layer's weights, bias, and calculated values (z and a).
*   `__init__`: Initializes the layer with the number of inputs and outputs.  Weights and bias are initialized randomly.
*   `forward`: Performs the forward pass through the layer, calculating the linear combination (z) and applying the specified activation function (a).
*   `relu_activation`, `sigmoid_activation`, `tanh_activation`:  Implement common activation functions.

### `NeuralNetwork` Class

*   Represents the complete neural network.
*   `__init__`: Initializes the network by creating a list of `Layer` objects, based on the provided `size` list. The `size` list defines the number of neurons in each layer.
*   `train`: (Currently a placeholder) This method would be used to train the network using training data.
*   `predict`: (Currently a placeholder) This method would be used to make predictions using the trained network.

## Usage

1.  **Initialization:** Instantiate a `NeuralNetwork` object, providing a `size` list defining the architecture of the network.  For example:
    ```python
    size = [2, 3, 1]  # 2 inputs, 3 hidden neurons, 1 output
    network = NeuralNetwork(size)
    ```

2.  **Training:** (Not implemented - requires additional code) You would need to implement the `train` method to provide training data and labels.

3.  **Prediction:** (Not implemented - requires additional code) You would need to implement the `predict` method to use the trained network for making predictions.

## Limitations

*   This is a basic implementation and lacks features such as:
    *   Backpropagation for training.
    *   Optimization algorithms.
    *   Regularization techniques.
    *   More advanced activation functions.
*   The `train` and `predict` methods are placeholders and need to be implemented for full functionality.

## Future Enhancements

*   Implement backpropagation for training.
*   Add optimization algorithms (e.g., Gradient Descent, Adam).
*   Include regularization techniques (e.g., L1, L2).
*   Explore different activation functions.
*   Add support for different loss functions.
