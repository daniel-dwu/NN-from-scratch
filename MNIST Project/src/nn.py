'''
Currently supports input layer -> hidden layers w/ relu -> output layer w/ softmax. Everything is fully connected. Cross-entropy loss. Has dropout.
'''

import numpy as np
from tqdm import tqdm

def softmax(vec: np.array) -> np.array:
  exp_x = np.exp(vec - np.max(vec))
  return exp_x/np.sum(exp_x)

def softmax_jacob(vec: np.array) -> np.array:
  s = softmax(vec).flatten()
  return np.diag(s) - np.outer(s,s)

class NeuralNet:

  """
  Attributes:
    n_layers: int
    layers: list[int]
    weights: list[np.array]
      weights[i] is of shape(sizes[i-1], sizes[i])
    seed: int
  """

  def __init__(self, layers: list[int], seed: int):
    np.random.seed(seed)

    self.n_layers = len(layers)
    self.layers = layers.copy()

    self.weights = [None] + [np.random.normal(loc=0, scale=2e-1, size=(self.layers[i-1]+1, self.layers[i])) for i in range(1, self.n_layers)]

    return

  def feedforward(self, x: np.array, dropout_rate: float = 0):
    '''
    feed in a np array of shape (10,)
    returns tuple(z_activations, a_activations)
    each is a list of np.arrays for each layer
    '''

    assert(x.size == self.layers[0])
    z_act = [np.zeros((1,layer_size)) for layer_size in self.layers]
    a_act = [np.zeros((1,layer_size)) for layer_size in self.layers]

    z_act[0] = np.reshape(x, (1,self.layers[0])).copy()
    a_act[0] = z_act[0].copy()

    for i in range(1, self.n_layers):
      # activations[i] should have shape 1 x self.layers[i]
      # append one to simulate biases, matrix multiply by weights, and apply nonlinearity
      z_act[i] = np.append(a_act[i-1], [[1]], axis = 1) @ self.weights[i]
      if i != self.n_layers-1:
        # if in a hidden layer, apply dropout and relu
        dropped = np.random.rand(*z_act[i].shape) <= dropout_rate
        z_act[i] = z_act[i] * (1-dropped) - dropped
        a_act[i] = z_act[i] * (z_act[i]>=0)
      else:
        # if in an output layer, apply softmax
        a_act[i] = softmax(z_act[i])

    return (z_act, a_act)
  
  def predict(self, x: np.array) -> int:
    '''
    feed in single example, returns most confident prediction class
    '''
    (z_act, a_act) = self.feedforward(x)
    return np.argmax(a_act[-1])

  def accuracy(self, x_train: list[np.array], y_train: list[np.array]) -> float:
    '''
    feed in a batch of x and y, return accuracy on that batch
    '''
    return sum([int(self.predict(x) == np.argmax(y)) for x, y in zip(x_train, y_train)])/len(x_train)

  def surprise(self, y: np.array, y_hat: np.array) -> float:
    '''
    feed in np arrays for prediction and label
    returns the loss, given by KL divergence
    '''

    return np.dot(y, -np.log(y_hat)) 
  
  def loss(self, x_batch: list[np.array], y_batch: list[np.array]) -> float:
    '''
    feed in batch of x and y
    returns the average loss over the whole batch
    '''

    assert(len(x_batch) == len(y_batch))
    totalcost = 0

    for x, y in zip(x_batch, y_batch):
      (z_act, a_act) = self.feedforward(x)
      y_hat = a_act[-1].flatten()
      totalcost += self.surprise(y, y_hat)/len(x_batch)

    return totalcost


  def backprop(self, x: np.array, y: np.array, dropout_rate: float) -> list[np.array]:
    '''
    feed in x and y
    return gradient of weights for that example
    list of np arrays, one for each layer
    '''

    a_grad = [np.zeros((1,layer_size)) for layer_size in self.layers]
    z_grad = [np.zeros((1,layer_size)) for layer_size in self.layers]
    w_grad = [None] + [np.zeros((self.layers[i-1]+1, self.layers[i])) for i in range(1, self.n_layers)]
    # a_grad[i] is ∂loss/activations of layer i
    # z_grad[i] is ∂loss/∂pre-nonlinearity activations of layer i
    # w_grad[i] is ∂loss/∂weights from layer i-1 to layer i

    (z_act, a_act) = self.feedforward(x, dropout_rate)

    # print(a_act[1:])

    for i in range(self.n_layers-1, 0, -1):
      if i == self.n_layers-1:
        a_grad[i] = np.reshape(y, (1, self.layers[-1])) * -1/a_act[-1]
        z_grad[i] = a_grad[i]  @ softmax_jacob(z_act[i])
      else:
        a_grad[i] = (z_grad[i+1] @ np.transpose(self.weights[i+1]))[0, 0:-1]
        z_grad[i] = a_grad[i] * (z_act[i] >= 0)

      w_grad[i] = np.outer(np.append(a_act[i-1], [[1]], axis = 1), z_grad[i])

    return w_grad
    
  def gradient_descent(self, x_batch: list[np.array], y_batch: list[np.array], learning_rate: float, dropout_rate: float) -> list[np.array]:
    '''
    feed in x batch and y batch
    adjusts all weights according to gradient and learning rate
    '''
    assert(len(x_batch) == len(y_batch))

    total_w_grad = [None] + [np.zeros((self.layers[i-1]+1, self.layers[i])) for i in range(1, self.n_layers)]
    for x, y in zip(x_batch, y_batch):
      w_grad = self.backprop(x, y, dropout_rate)
      for i in range(1, self.n_layers):
        total_w_grad[i] += w_grad[i]/len(x_batch)
    
    for i in range(1, self.n_layers):
      self.weights[i] -= total_w_grad[i] * learning_rate

    return total_w_grad

  def train(self, x_train: list[np.array], y_train: list[np.array], x_val: list[np.array], y_val: list[np.array], batch_size: int, initial_learning_rate: float, dropout_rate: float, epochs: int) -> list[float]:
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
          dropout_rate,
        )

      train_loss_history[epoch] = self.loss(x_train, y_train)
      train_accuracy_history[epoch] = self.accuracy(x_train, y_train)

      val_loss_history[epoch] = self.loss(x_val, y_val)
      val_accuracy_history[epoch] = self.accuracy(x_val, y_val)
    
    return train_loss_history, val_loss_history, train_accuracy_history, val_accuracy_history
