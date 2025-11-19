I did this project over the course of a couple weeks in summer 2024, and haven't looked at it since. I decided to put on my GitHub as a tangible code sample, as all other programming projects that I have worked on are in private repos not owned by me. Note: this readme file was generated entirely with AI. Could be some problems with it.

# Neural Networks from Scratch

A comprehensive implementation of neural networks from scratch using only NumPy for the MNIST digit classification task. This project demonstrates the fundamental concepts of deep learning by implementing both fully connected and convolutional neural networks without any high-level frameworks like TensorFlow or PyTorch.

## Project Structure

```
NN-from-scratch/
└── MNIST Project/
    ├── data/
    │   └── mnist.pkl.gz          # MNIST dataset
    ├── src/
    │   ├── nn.py                 # Fully connected neural network
    │   ├── cnn.py                # Convolutional neural network
    │   ├── layertypes.py         # Layer type implementations
    │   ├── activations.py        # Activation functions and Jacobians
    │   ├── data_loader.py        # Data loading and visualization utilities
    │   ├── nn_tester.py          # Training and evaluation script for FFN
    │   ├── cnn_tester.py         # Training and evaluation script for CNN
    │   ├── scikit_nn.py          # Baseline using sklearn MLPClassifier
    │   └── scikit_svm.py         # Baseline using sklearn SVM
    └── venv/                     # Virtual environment
```

## Features

### Fully Connected Neural Network (`nn.py`)

- **Architecture**: Multi-layer feedforward network with configurable layer sizes
- **Activations**: 
  - ReLU activation for hidden layers
  - Softmax activation for output layer
- **Regularization**: Dropout support for preventing overfitting
- **Loss Function**: Cross-entropy (KL divergence)
- **Optimization**: 
  - Mini-batch gradient descent
  - Learning rate decay (linear schedule)
  - Manual backpropagation algorithm
- **Features**:
  - Forward propagation with dropout
  - Backward propagation computing gradients
  - Training loop with validation monitoring
  - Prediction and accuracy evaluation

### Convolutional Neural Network (`cnn.py`)

- **Modular Architecture**: Composable layer-based design
- **Supported Layers**:
  - **Filter Layer**: Convolutional layers with custom filter sizes and strides
  - **ReLU Layer**: Rectified linear unit activation
  - **Max Pool Layer**: Max pooling for downsampling
  - **Flatten Layer**: Converts multi-dimensional tensors to vectors
  - **Feedforward Layer**: Fully connected layers with bias
  - **Softmax Layer**: Softmax activation for classification
- **Forward & Backward Propagation**: Complete implementation for each layer type
- **Training**: Mini-batch SGD with learning rate decay

### Layer Implementations (`layertypes.py`)

Each layer type implements:
- `forward()`: Forward pass computation
- `backward()`: Gradient computation with respect to inputs
- `backprop()`: Weight gradient computation (for trainable layers)
- `adjust()`: Weight update mechanism (for trainable layers)

## Requirements

- Python 3.12+
- NumPy
- Matplotlib
- scikit-learn
- seaborn
- tqdm

## Setup

1. Navigate to the project directory:
```bash
cd "MNIST Project"
```

2. Activate the virtual environment:
```bash
source venv/bin/activate  # On macOS/Linux
# or
venv\Scripts\activate     # On Windows
```

3. The required packages should already be installed in the venv. If not, install them:
```bash
pip install numpy matplotlib scikit-learn seaborn tqdm
```

## Usage

### Training a Fully Connected Neural Network

Run the test script for the feedforward neural network:

```bash
python src/nn_tester.py
```

This will:
- Load the MNIST dataset
- Create a neural network with architecture [784, 50, 50, 10]
- Train for 5 epochs with batch size 50
- Evaluate on validation set
- Display training/validation loss and accuracy curves
- Show confusion matrix
- Display incorrectly classified examples with confidence scores

### Training a Convolutional Neural Network

Run the test script for the CNN:

```bash
python src/cnn_tester.py
```

The default CNN architecture:
- Conv layer: 5 filters of size 5x5, stride 1
- ReLU activation
- Conv layer: 5 filters of size 3x3, stride 2
- ReLU activation
- Max pooling: 3x3 filter, stride 2
- Flatten layer
- Fully connected layer
- Softmax output

### Comparing with Baselines

Run the baseline comparisons:

```bash
python src/scikit_nn.py   # sklearn MLPClassifier
python src/scikit_svm.py  # sklearn SVM
```

## Implementation Details

### Neural Network Architecture

**Feedforward Network (`nn.py`)**:
- Input layer: 784 neurons (28×28 flattened MNIST images)
- Hidden layers: Configurable, default [50, 50]
- Output layer: 10 neurons (one per digit class)
- Weight initialization: Gaussian distribution (mean=0, std=0.2)
- Bias terms: Included as additional column in weight matrices

### Backpropagation

The implementation includes manual backpropagation:
- Gradient computation through chain rule
- Jacobian matrices for activation functions
- Efficient gradient accumulation over mini-batches
- Support for dropout during training

### Training Process

- **Loss Function**: Cross-entropy (negative log-likelihood)
- **Optimizer**: Stochastic Gradient Descent with mini-batches
- **Learning Rate**: Linear decay from initial learning rate to 0
- **Validation**: Monitors both training and validation sets
- **Metrics**: Tracks loss and accuracy per epoch

## Key Algorithms Implemented

1. **Forward Propagation**: Sequential computation through layers
2. **Backpropagation**: Gradient computation via chain rule
3. **Softmax with Numerical Stability**: Subtracts max before exponentiation
4. **ReLU Activation**: Element-wise max(0, x)
5. **Convolution Operation**: Manual implementation with stride and padding handling
6. **Max Pooling**: Downsampling with gradient routing
7. **Dropout**: Random neuron deactivation during training

## Visualization Features

The testing scripts include:
- Training/validation loss curves
- Training/validation accuracy curves
- Confusion matrices
- Example visualizations (correct and incorrect predictions)
- Confidence score heatmaps for predictions

## Notes

- This is an educational project demonstrating neural network fundamentals
- The implementations prioritize clarity and educational value over performance optimization
- Some layers (particularly in `layertypes.py`) may have minor bugs or incomplete implementations that are noted in the code
- The project uses standard NumPy operations without GPU acceleration

## Future Enhancements

Potential improvements:
- Batch normalization
- Additional optimizers (Adam, RMSprop)
- More activation functions
- Better weight initialization strategies
- Data augmentation
- Model saving/loading functionality
- Additional regularization techniques

## License

[Specify your license here]

## Author

[Your name]

