# %%
import numpy as np
import data_loader
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import seaborn as sns
import importlib
# %%

import cnn
importlib.reload(cnn)

# %%
training_data, validation_data, test_data = data_loader.load_data()

x_train = [training_data[0][i, :].reshape(28, 28, 1) for i in range(training_data[0].shape[0])]
y_train = [training_data[1][i] for i in range(training_data[1].shape[0])]
y_train_ohe = [np.eye(10)[c] for c in y_train]

x_val = [validation_data[0][i, :].reshape(28, 28, 1) for i in range(validation_data[0].shape[0])]
y_val = [validation_data[1][i] for i in range(validation_data[1].shape[0])]
y_val_ohe = [np.eye(10)[c] for c in y_val]

x_test = [test_data[0][i, :].reshape(28, 28, 1) for i in range(test_data[0].shape[0])]
y_test = [test_data[1][i] for i in range(test_data[1].shape[0])]
y_test_ohe = [np.eye(10)[c] for c in y_test]
# %%

layers = [
  ('filter', {'num_filters': 5, 'filter_size': 5, 'stride': 1}),
  ('relu', {}),
  ('filter', {'num_filters': 5, 'filter_size': 3, 'stride': 2}),
  ('relu', {}),
  ('maxpool', {'filter_size': 3 , 'stride': 2}),
  ('flatten', {}),
  ('feedforward', {}),
  ('softmax', {})
  ]

shapes = [
  (28, 28, 1),
  (28, 28, 5),
  (28, 28, 5),
  (14, 14, 5),
  (14, 14, 5),
  (7, 7, 5),
  (245,),
  (10,),
  (10,),
  ]


# %%
net = cnn.ConvolutionalNeuralNet(
  layers = layers,
  shapes = shapes,
  seed = 42,
)

# %%
def train_net():
  print("Training Neural Net")
  return net.train(
    x_train = x_train, 
    y_train = y_train_ohe, 
    x_val = x_val, 
    y_val = y_val_ohe, 
    batch_size = 50,
    initial_learning_rate = 2e-1,
    epochs = 5,
    )

# %%
def evaluate_net() -> list[int]:
  predictions = [int(a) for a in [net.predict(x) for x in x_val]]  
  num_correct = sum(int(y_hat == y) for y_hat, y in zip(predictions, y_val))
  print("Accuracy using my neural network")
  print("%s of %s values correct." % (num_correct, len(x_val)))
  return predictions 

# %%
def show_wrong_example(ind: int):
  wrong_indices = [i for i in range(len(x_val)) if predictions[i] != y_val[i]]
  i = wrong_indices[ind]
  data_loader.display_image(x_val[i].reshape(28, 28))
  print("Example %s - prediction: %s, label: %s" % (i, predictions[i], y_val[i]))
  show_confidence(i)

# %%
def show_right_example(ind: int):
  right_indices = [i for i in range(len(x_val)) if predictions[i] == y_val[i]]
  i = right_indices[ind]
  data_loader.display_image(x_val[i].reshape(28, 28))
  print("Example %s - prediction: %s, label: %s" % (i, predictions[i], y_val[i]))
  show_confidence(i)

# %%
def show_confidence(i: int):
  probabilities = net.feedforward(x_val[i])[1][-1]
  probabilities_2d = probabilities.reshape(1, -1)
  plt.figure(figsize=(10, 2))
  sns.heatmap(probabilities_2d, annot=True, cmap='viridis', cbar=True, xticklabels=[f'Class {i}' for i in range(10)], yticklabels=['Probability'])
  plt.title('confidence in classes for example %s' % (i))
  plt.show()

# %%
def show_confusion():
  cm = confusion_matrix(y_val, predictions)
  disp = ConfusionMatrixDisplay(confusion_matrix=cm)
  disp.plot(cmap=plt.cm.Blues)  # You can change the colormap as needed
  plt.show()

# %%
def plot_loss():
  epochs = np.array([i for i in range(len(train_loss_history))])
  plt.plot(epochs, train_loss_history, label='Training Loss', color = 'blue')
  plt.plot(epochs, val_loss_history, label='Validation Loss', color = 'red')
  plt.title('Loss curves')
  plt.xlabel('epochs')
  plt.ylabel('Loss (surprise)')
  plt.legend()
  plt.show()

# %%
def plot_accuracy():
  epochs = np.array([i for i in range(len(train_accuracy_history))])
  plt.plot(epochs, train_accuracy_history, label='Training Loss', color = 'blue')
  plt.plot(epochs, val_accuracy_history, label='Validation Loss', color = 'red')
  plt.title('Accuracy curves')
  plt.xlabel('epochs')
  plt.ylabel('accuracy')
  plt.legend()
  plt.show()

# %%
train_loss_history, val_loss_history, train_accuracy_history, val_accuracy_history = train_net()

# %%
predictions = evaluate_net()

# %%
for i in range(10):
  show_wrong_example(i)

# %%
for i in range(10):
  show_wrong_example(i)

# %%
plot_loss()

# %%
plot_accuracy()

# %%
show_confusion()

# %%
