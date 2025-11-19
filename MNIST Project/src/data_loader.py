# %%
import pickle
import gzip
import numpy as np
import matplotlib.pyplot as plt

# %%
def reshape_data(data: tuple[np.ndarray]) -> tuple[np.ndarray]:
  # takes a tuple of (n x 728, n) and returns a tuple of (n x 28 x 28, n x 10)
  return (data[0].reshape(data[0].shape[0], 28, 28), np.eye(10)[data[1]])

# %%
def load_data() -> tuple[np.ndarray]:
  f = gzip.open('../data/mnist.pkl.gz', 'rb')
  training_data, validation_data, test_data = pickle.load(f, encoding = "latin1")
  f.close()
  return (training_data, validation_data, test_data)

# %%
def display_image(pixels: np.ndarray, title = None):
  plt.imshow(pixels, cmap='gray')
  plt.colorbar()
  if not(title is None):
    plt.title(title)
  plt.show()

# %%
