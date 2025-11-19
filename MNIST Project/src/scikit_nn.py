# %%
from sklearn.neural_network import MLPClassifier
import data_loader
 
# %%
training_data, validation_data, test_data = data_loader.load_data()

(x_train, y_train) = training_data
(x_val, y_val) = validation_data
(x_test, y_test) = test_data

# %% 
def train_clf():
    print("Training MLP")
    clf = MLPClassifier(solver='lbfgs', alpha=1e-5, hidden_layer_sizes=(10, 10), random_state=1, max_iter = 5000)
    clf.fit(training_data[0], training_data[1])
    return clf

# %%
def evaluate_clf(clf) -> list[int]:
    predictions = [int(a) for a in clf.predict(x_val)]  
    num_correct = sum(int(y_hat == y) for y_hat, y in zip(predictions, y_val))
    print("Baseline classifier using a skit NN.")
    print("%s of %s values correct." % (num_correct, x_val.shape[0]))
    return predictions

# %%
clf = train_clf()

# %%
predictions = evaluate_clf(clf)

# %%
def show_wrong_example(ind: int):
    wrong_indices = [i for i in range(x_val.shape[0]) if predictions[i] != y_val[i]]
    i = wrong_indices[ind]
    data_loader.display_image(x_val[i].reshape(28, 28))
    print("Example %s - prediction: %s, label: %s" % (i, predictions[i], y_val[i]))

# %%
