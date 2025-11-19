import numpy as np

def relu(vec: np.array) -> np.array:
  return vec * (vec>=0)

def relu_jacob(vec:np.array) -> np.array:
  return np.diag((vec>=0).flatten())

def softmax(vec: np.array) -> np.array:
  exp_x = np.exp(vec - np.max(vec))
  return exp_x/np.sum(exp_x)

def softmax_jacob(vec: np.array) -> np.array:
  s = softmax(vec).flatten()
  return np.diag(s) - np.outer(s,s)

def sigmoid(vec: np.array) -> np.array:
  return 1/(1+np.exp(-vec))

def sigmoid_jacob(vec: np.array) -> np.array:
  return np.diag(sigmoid(vec) * (1-sigmoid(vec)))

def no_activation(vec: np.array) -> np.array:
  return vec

def no_activation_jacob(vec: np.array) -> np.array:
  return np.identity(vec.size)