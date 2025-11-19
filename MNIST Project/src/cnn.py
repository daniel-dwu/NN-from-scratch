import numpy as np
from tqdm import tqdm
import layertypes


class ConvolutionalNeuralNet:

  def __init__(self, shapes: list[tuple[int]], layers: list[tuple[str, dict]], seed: int):
    np.random.seed(seed)

    self.n_layers = len(layers)
    self.shapes = shapes
    self.layers = [None] * self.n_layers

    for i, (layer_type, parameters) in enumerate(layers):
      if layer_type == "flatten":
        self.layers[i] = layertypes.flatten_layer(input_shape = shapes[i], output_shape = shapes[i+1])
      if layer_type == "relu":
        self.layers[i] = layertypes.relu_layer(input_shape = shapes[i], output_shape = shapes[i+1])
      if layer_type == "softmax":
        self.layers[i] = layertypes.softmax_layer(input_shape = shapes[i], output_shape = shapes[i+1])
      if layer_type == "maxpool":
        self.layers[i] = layertypes.maxpool_layer(input_shape = shapes[i], output_shape = shapes[i+1], **parameters)
      if layer_type == "feedforward":
        self.layers[i] = layertypes.feedforward_layer(input_shape = shapes[i], output_shape = shapes[i+1])
      if layer_type == "filter":
        self.layers[i] = layertypes.filter_layer(input_shape = shapes[i], output_shape = shapes[i+1], **parameters)

    return
  
  def feedforward(self, x: np.array, dropout_rate: float = 0):
    '''
    feed in a np array of shape (10,)
    returns tuple(z_activations, a_activations)
    each is a list of np.arrays for each layer
    '''

    assert(x.shape == self.shapes[0])
    activations = [None] * (self.n_layers+1)
    # activations[i] goes into the ith layer, activations[i+1] 
    activations[0] = x.copy()

    for i, layer in enumerate(self.layers):
      activations[i+1] = layer.forward(activations[i])

    return activations
  
  def predict(self, x: np.array) -> int:
    '''
    feed in single example, returns most confident prediction class
    '''
    activations = self.feedforward(x)
    return np.argmax(activations[-1])

  def accuracy(self, x_batch: list[np.array], y_batch: list[np.array]) -> float:
    '''
    feed in a batch of x and y, return accuracy on that batch
    '''
    return sum([int(self.predict(x) == np.argmax(y)) for x, y in zip(x_batch, y_batch)])/len(x_batch)

  def cros_entropy(self, y: np.array, y_hat: np.array) -> float:
    '''
    feed in np arrays for prediction and label
    returns the loss, given by KL divergence
    '''
    return -np.dot(y, np.log(y_hat)) 
  
  def output_grad(self, y: np.array, output_activations: np.array):
    '''
    if the activations coming out of net are output_activations, but label is y
    return gradient wrt output_activations
    '''
    return -y * 1/output_activations

  def loss(self, x_batch: list[np.array], y_batch: list[np.array]) -> float:
    '''
    feed in batch of x and y
    returns the average loss over the whole batch
    '''

    assert(len(x_batch) == len(y_batch))
    totalcost = 0

    for x, y in zip(x_batch, y_batch):
      activations = self.feedforward(x)
      y_hat = activations[-1]
      totalcost += self.scross_entropy(y, y_hat)/len(x_batch)

    return totalcost


  def backprop(self, x: np.array, y: np.array) -> list[np.array]:
    '''
    feed in x and y
    return gradient of weights for that example
    list of np arrays, one for each layer
    for non-weight layers, keeps as None
    '''

    activations = self.feedforward(x)
    a_grad = [None] * self.n_layers
    w_grad = [None] * self.n_layers
    # activation_gradients[i] is a numpy array of shape self.layers[i+1], holding ∂loss/∂output activations from layer i
    a_grad[-1] = self.output_grad(y, activations[-1])
    
    for i in range(self.n_layers-1, -1, -1):
      if i>0:
        a_grad[i-1] = self.layers[i].backward(activations[i], a_grad[i])
      if(isinstance(self.layers[i], layertypes.feedforward_layer) or isinstance(self.layers[i], layertypes.filter_layer)):
        w_grad[i] = self.layers[i].backprop(activations[i], a_grad[i])

    return w_grad
    
  def gradient_descent(self, x_batch: list[np.array], y_batch: list[np.array], epsilon: float) -> list[np.array]:
    '''
    feed in x batch and y batch
    adjusts all weights according to gradient and learning rate
    '''
    assert(len(x_batch) == len(y_batch))

    total_w_grad = [None] * self.n_layers
    for x, y in zip(x_batch, y_batch):
      w_grad = self.backprop(x, y)
      for i in range(self.n_layers):
        if not(w_grad[i] is None):
          total_w_grad[i] += w_grad[i]/len(x_batch)
    
    for i in range(self.n_layers):
      if not(total_w_grad[i] is None):
        self.layers[i].adjust(total_w_grad[i], epsilon)

    return total_w_grad

  def train(self, x_train: list[np.array], y_train: list[np.array], x_val: list[np.array], y_val: list[np.array], batch_size: int, initial_learning_rate: float, epochs: int) -> list[float]:
    '''
    feed in list of data
    does outer loop of training using SGD
    returns loss and accuracy history over all epochs for both train and validation sets
    '''

    assert(len(x_train) == len(y_train) and len(x_val) == len(y_val))

    train_loss_history = [0] * epochs
    train_accuracy_history = [0] * epochs
    val_loss_history = [0] * epochs
    val_accuracy_history = [0] * epochs

    for epoch in tqdm(list(range(epochs))):
      shuffle_perm = np.random.permutation(len(x_train))

      for b in range(len(x_train)//batch_size):
        self.gradient_descent(
          [x_train[i] for i in shuffle_perm[b*batch_size : (b+1)*batch_size]], 
          [y_train[i] for i in shuffle_perm[b*batch_size : (b+1)*batch_size]],
          initial_learning_rate * (1 - epoch/epochs),
        )

      train_loss_history[epoch] = self.loss(x_train, y_train)
      train_accuracy_history[epoch] = self.accuracy(x_train, y_train)

      val_loss_history[epoch] = self.loss(x_val, y_val)
      val_accuracy_history[epoch] = self.accuracy(x_val, y_val)
    
    return train_loss_history, val_loss_history, train_accuracy_history, val_accuracy_history

