import numpy as np
import math

'''
__init__
  Args:
    - input_shape (tuple)
    - output_shape (tuple)
    - layer hyperparameters
  Sets:
    - all class attributes to arguments
    - asserts that output_shape matches input_shape and hyperparameters

Forward
  Args:
    - input activations (np array of input_shape)
  Returns:
    - output activations (np array of output_shape)

Backward
  Args:
    - input activations (np array of input_shape)
    - gradient of loss wrt input activations of next layer (np array of output_shape)
  Returns:
    - gradient of loss wrt input activations of this layer (np array of input_shape)

Backprop
  Args:
    - input activations (np array of input_shape)
    - gradient of loss wrt input activations of next layer (np array of output_shape)
    - learning rate epsilon (float)
  Sets:
    - takes epsilon step size down gradient for weights
  Returns:
    - gradient of loss wrt weights of this layer (np array of shape self.weights)


'''

def ceil(x: float):
  return math.ceil(x)

#-----------------------------------------------------------

class flatten_layer:

  def __init__(self, input_shape: tuple, output_shape: tuple):
    assert(math.prod(input_shape) == math.prod(output_shape))
    assert(len(output_shape) == 1)
    self.input_shape = input_shape
    self.output_shape = output_shape

  def forward(self, input_act: np.array):
    return input_act.flatten()

  def backward(self, input_act: np.array, output_grad: np.array):
    return output_grad.reshape(self.input_shape)
  
#-----------------------------------------------------------

class relu_layer:
  ''' applies componentwise '''
  def __init__(self, input_shape: tuple, output_shape: tuple):
    assert(input_shape == output_shape)
    self.input_shape = input_shape
    self.output_shape = output_shape

  def forward(self, input_act: np.array):
    return input_act * (input_act >=0)
  
  def backward(self, input_act: np.array, output_grad: np.array):
    return output_grad * (input_act >= 0)

#-----------------------------------------------------------

class softmax_layer:
  ''' only supports flat arrays '''
  def __init__(self, input_shape: tuple, output_shape: tuple):
    assert(input_shape == output_shape)
    assert(len(input_shape) == 1)
    self.input_shape = input_shape
    self.output_shape = output_shape

  def forward(self, input_act: np.array):
    input_act = np.exp(input_act - np.max(input_act))
    input_act/np.sum(input_act)
  
  def backward(self, input_act: np.array, output_grad: np.array):
    jacobian = np.diag(input_act) - np.outer(input_act,input_act) 
    return np.reshape(output_grad, (1, -1)) @ jacobian

#-----------------------------------------------------------

class maxpool_layer:
  ''' only supports 3d tensors, applies per-channel (3rd dimension), filter assumed to be square and odd lenth'''
  def __init__(self, input_shape: tuple, output_shape: tuple, filter_size: int, stride: int):
    assert(len(input_shape) == 3 and len(output_shape) == 3)
    assert(input_shape[2] == output_shape[2])
    assert(ceil(input_shape[0]/stride) == output_shape[0])
    assert(ceil(input_shape[1]/stride) == output_shape[1])
    assert(filter_size%2 == 1)
    self.input_shape = input_shape
    self.output_shape = output_shape
    self.filter_size = filter_size
    self.stride = stride

  def forward(self, input_act: np.array):
    output = np.zeros(self.output_shape)
    rad = self.filter_size//2
    for i, j in np.ndindex(self.output_shape[:-1]):
      # calculate rectangle in input for which filter reaches 
      icent, jcent = i*self.stride, j*self.stride
      ileft, iright = min(icent, rad), min(self.input_shape[0]-1-icent, rad)
      jleft, jright = min(jcent, rad), min(self.input_shape[1]-1-jcent, rad)
      output[i, j, :] = np.max(input_act[icent-ileft : icent+iright+1, jcent-jleft : jcent+jright+1, :], axis = (0,1))

    return output
  
  def backward(self, input_act: np.array, output_grad: np.array):
    output_act = self.forward(input_act)
    in_grad = np.zeros(self.input_shape)
    rad = self.filter_size//2
    for i, j in np.ndindex(self.input_shape[:-1]):
      # calculate rectangle in output for which i,j contributed
      ileft = max(0,ceil((i-rad)/self.stride))
      iright = min((i+rad)//self.stride, self.output_shape[0]-1)
      jleft = max(0,ceil((j-rad)/self.stride))
      jright = min((j+rad)//self.stride, self.output_shape[1]-1)

      slices = (slice(ileft, iright), slice(jleft, jright), slice(None))
      in_grad[i, j, :] = np.tensordot(
        (input_act[i, j, :] == output_act[slices]).astype(int), 
        output_grad[slices],
        axes = ([0,1], [0,1]))
      
      np.sum((input_act[i, j, :] == output_act[slices]).astype(int) * output_grad[slices], axis = (0,1))

    return in_grad

#-----------------------------------------------------------

class feedforward_layer:
  ''' only supports 3d tensors, applies per-channel (3rd dimension), filter assumed to be square and odd lenth'''
  def __init__(self, input_shape: tuple, output_shape: tuple):
    assert(len(input_shape) == 1 and len(output_shape) == 1)
    self.input_shape = input_shape
    self.output_shape = output_shape
    self.weights = np.zeros((input_shape[0]+1, output_shape[0]))

  def forward(self, input_act: np.array):
    assert(input_act.shape == self.input_shape)
    return (np.reshape(np.append(input_act, [1]), (1, -1)) @  self.weights).flatten()
  
  def backward(self, input_act: np.array, output_grad: np.array):
    return (np.reshape(output_grad, (-1,1)) @ np.transpose(self.weights)).flatten()[0:-1]

  def backprop(self, input_act: np.array, output_grad: np.array):
    w_grad = np.outer(np.append(input_act, [1]), output_grad)
    return w_grad

  def adjust(self, direction: np.array, epsilon: float):
    assert(direction.shape == self.weights.shape)
    self.weights -= direction * epsilon
    return
  
#-----------------------------------------------------------

class filter_layer:
  ''' only supports k '''
  def __init__(self, input_shape: tuple, output_shape: tuple, num_filters: int, filter_size: int, stride: int):
    assert(len(input_shape) == 3 and len(output_shape) == 3)
    assert(output_shape[2] == num_filters)
    assert(ceil(input_shape[0]/stride) == output_shape[0])
    assert(ceil(input_shape[1]/stride) == output_shape[1])
    assert(filter_size%2 == 1)

    self.input_shape = input_shape
    self.output_shape = output_shape
    self.num_filters = num_filters
    self.filter_size = filter_size
    self.stride = stride
    self.weights = np.zeros((filter_size, filter_size, input_shape[2], num_filters))

  def forward(self, input_act: np.array):
    assert(input_act.shape == self.input_shape)
    output = np.zeros(self.output_shape)
    rad = self.filter_size//2
    for i, j in np.ndindex(self.output_shape[:-1]):
      # calculate rectangle (which goes fully through 3rd dim) in input for which filter reaches 
      icent, jcent = i*self.stride, j*self.stride
      ileft = min(icent, rad)
      iright = min(self.input_shape[0]-1-icent, rad)
      jleft = min(jcent, rad)
      jright = min(self.input_shape[1]-1-jcent, rad)

      output[i, j, :] = np.tensordot(
        input_act[icent-ileft : icent+iright+1, jcent-jleft : jcent+jright+1, :], 
        self.weights[rad-ileft : rad+iright+1, rad-jleft : rad+jleft+1, :, :], 
        axes = ([0,1,2], [0,1,2]))
        
    return output
  
  def backward(self, input_act: np.array, output_grad: np.array):
    in_grad = np.zeros(self.input_shape)
    rad = self.filter_size//2
    for i, j in np.ndindex(self.input_shape[-1]):
      # calculate rectangle in output for which i,j contributes
      ileft = max(0,ceil((i-rad)/self.stride)), 
      iright = min((i+rad)//self.stride, self.output_shape[0]-1)
      jleft = max(0,ceil((j-rad)/self.stride))
      jright = min((j+rad)//self.stride, self.output_shape[1]-1)

      out_slice = (slice(ileft, iright), slice(jleft, jright), slice(None))
      # multiply by stride to get centers and subtract i,j from centers to get offset which is filter position
      filter_slice = (slice(i-iright*self.stride+rad, i-ileft*self.stride+rad+1, self.stride), 
                      slice(j-jright*self.stride+rad, j-jleft*self.stride+rad+1, self.stride), slice(None), slice(None))
      
      in_grad[i, j, :] = np.tensordot(
        self.weights[filter_slice], 
        output_grad[out_slice], 
        axes = ([0,1,2], [0,1,3]))
      
    return in_grad
  
  def backprop(self, input_act: np.array, output_grad: np.array):
    w_grad = np.zeros(self.weights.shape)
    rad = self.filter_size//2
    for i, j in zip(self.filter_size, self.filter_size):
      # calculate rectangle of stride multiples (centers of where filters are applied) that are in range for i,j
      ileft = max(0, ceil((i-rad)/self.stride))
      iright = min(self.ouput_shape[0]-1, (self.input_shape[0]-1-(i-rad))//self.stride)
      jleft = max(0, ceil((j-rad)/self.stride))
      jright = min(self.output_shape[1]-1, (self.input_shape[1]-1-(j-rad))//self.stride)

      input_slice = (slice(ileft*self.stride+(i-rad), iright*self.stride+(i-rad)+1, self.stride),
                     slice(jleft*self.stride+(j-rad), jright*self.stride+(j-rad)+1, self.stride), slice(None))
      output_slice = (slice(ileft, iright+1), slice(jleft, jright+1), slice(None))

      w_grad[i, j, :, :] = np.tensordot(
        input_act[input_slice], 
        output_grad[output_slice],
        axes = ([0, 1], [0, 1])
      )
    
    return w_grad
  
  def adjust(self, direction: np.array, epsilon: float):
    assert(direction.shape == self.weights.shape)
    self.weights -= direction * epsilon
    return