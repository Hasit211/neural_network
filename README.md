# Neural Network from Scratch: MNIST Digit Classifier

A fully connected neural network built from scratch using only **NumPy**, trained to recognize handwritten digits from the MNIST dataset. No deep learning frameworks are used. Forward propagation, backpropagation, and gradient descent are all implemented by hand.

## Overview

Each MNIST image is 28×28 pixels, which is flattened into a vector of 784 inputs. The network passes this vector through one hidden layer and outputs a probability for each digit from 0 to 9.

```
784 inputs  →  [Hidden layer: 10 neurons, ReLU]  →  [Output layer: 10 neurons, Softmax]  →  digit 0–9
```

| Component | Choice |
|---|---|
| Architecture | 784 → 10 → 10 |
| Hidden activation | ReLU |
| Output activation | Softmax |
| Loss | Categorical cross-entropy |
| Optimizer | Full-batch gradient descent |
| Weight initialization | He initialization |
| Learning rate | 0.5 |
| Iterations | 1000 |
| Train / dev split | 80% / 20% |

## How It Works

### Forward propagation

```
Z1 = W1 · X + b1
A1 = ReLU(Z1)
Z2 = W2 · A1 + b2
A2 = softmax(Z2)
```

Every hidden neuron looks at all 784 pixels at once. It has 784 weights and one bias, and produces a single number. The output layer then combines the 10 hidden values into 10 class scores.

### Backpropagation

```
dZ2 = A2 - Y_one_hot
dW2 = (1/m) · dZ2 · A1ᵀ
db2 = (1/m) · Σ dZ2
dZ1 = (W2ᵀ · dZ2) * (Z1 > 0)
dW1 = (1/m) · dZ1 · Xᵀ
db1 = (1/m) · Σ dZ1
```

### Parameter update

```
W = W - learning_rate · dW
b = b - learning_rate · db
```

Total trainable parameters: (784×10 + 10) + (10×10 + 10) = **7,960**.

## Key Implementation Details

These choices were needed to make training work:

- **Pixel normalization (`/ 255`)**: Raw pixel values (0 to 255) make the pre-activations huge, which saturates the softmax and produces exploding gradients.
- **He initialization**: Weights are drawn from `randn * sqrt(2 / fan_in)`, which keeps activations at a stable scale across layers. Plain `np.random.rand` gives only positive weights and caused every ReLU to die after the first update, leaving accuracy stuck at about 9.5%.
- **Zero biases**: The random weights already break symmetry, so biases start at zero.
- **Numerically stable softmax**: The maximum is subtracted before exponentiating to avoid overflow.

## Getting Started

### Requirements

```
numpy
pandas
matplotlib
```

```bash
pip install numpy pandas matplotlib
```

### Dataset

Download the MNIST training set as a CSV (`mnist_train.csv`) with the label in the first column and 784 pixel columns after it. Place it in the same folder as the notebook.

### Run

```bash
jupyter notebook nural_network.ipynb
```

Run the cells in order. Training prints the loss, training accuracy, and dev accuracy every 100 iterations.

## Results

| Metric | Value |
|---|---|
| Train accuracy | _fill in_ |
| Dev accuracy | _fill in_ |

## Project Structure

```
.
├── nural_network.ipynb   # full implementation and training loop
├── mnist_train.csv       # dataset (not included)
└── README.md
```

## Possible Improvements

- Add more hidden neurons or a second hidden layer
- Use mini-batch or stochastic gradient descent
- Add momentum or Adam
- Add L2 regularization or dropout
- Plot loss and accuracy curves and visualize misclassified digits

## What I Learned

- A neuron takes in *every* input at once and produces *one* output. Pixels don't travel individually through the layers.
- Initialization and input scaling can decide whether a network learns at all, even when backpropagation is correct.
- The gradient of softmax with cross-entropy simplifies to `predictions - labels`.
