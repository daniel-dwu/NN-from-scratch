class softmax_layer(layer):

  def __init__(self, input_shape: tuple, output_shape: tuple, axis: int):
    assert(input_shape == output_shape)
    super(input_shape, output_shape)
    self.axis = axis

  def forward(self, input_act: np.array):
    input_act = np.exp(input_act - np.max(input_act, axis = self.axis))
    return input_act/np.sum(input_act, axis = self.axis)
  
  def backward(self, input_act: np.array, output_grad: np.array, epsilon: float = None):
    in_grad = np.zeros(self.input_shape)

    for index in np.ndindex(self.input_shape[:self.axis] + self.input_shape[self.axis+1:]):
      # iterate over index in every dimension except for self.axis, and take slice at this dimension
      slices = list(index)
      slices.insert(self.axis, slice(None))
      jacobian = np.diag(input_act[slices]) - np.outer(input_act[slices],input_act[slices]) 
      in_grad[slices] = np.reshape(output_grad[slices], (1, -1)) @ jacobian
    
    return in_grad