import numpy as np
import matplotlib.pyplot as plt

def create_data(sample_count = 500, radius = 0.7, seed = 30):
    np.random.seed(seed)
    X = np.random.uniform(-1,1, (sample_count, 2))
    y = (np.linalg.norm(X, axis = 1) < radius).astype(int)
    return X, y

X, y = create_data()
plt.scatter(X[:,0], X[:,1], c = y, cmap = 'bwr', edgecolors = 'k')
plt.title("Created Classification Data")
plt.show()

def normalize(X):
    mean = np.mean(X, axis = 0)
    std = np.std(X, axis = 0)
    return (X - mean) / std

X = normalize(X)

def split_data(X, y, test_size = 0.25, seed = 30):
    np.random.seed(seed)
    number_samples = X.shape[0]
    indices = np.random.permutation(number_samples)
    split_idx = int(number_samples * (1 - test_size))
    train_idx = indices[:split_idx]
    test_idx = indices[split_idx:]
    train_X = X[train_idx]
    train_y = y[train_idx]
    test_X = X[test_idx]
    test_y = y[test_idx]
    return train_X, train_y, test_X, test_y

train_X, train_y, test_X, test_y = split_data(X, y)

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def binary_cross_entropy(y_true, y_prediction):
    epsilon = 1e-8
    return -np.mean(y_true * np.log(y_prediction + epsilon) + (1 - y_true) * np.log(1 - y_prediction + epsilon)) 

n_features = train_X.shape[1]
w = np.random.randn(n_features) * 0.01
b = 0.0
lr = 0.01

def forward(X, w, b):
    z = X @ w + b
    y_hat = sigmoid(z)
    return y_hat

def calculate_gradients(X, y_true, y_hat):
    n = X.shape[0]
    dz = y_hat - y_true
    dw = (1 / n) * (X.T @ dz)
    db = (1 / n) * np.sum(dz)
    return dw, db

loss_history = []

for epoch in range(2000):
    y_hat = forward(train_X, w, b)
    loss = binary_cross_entropy(train_y, y_hat)
    loss_history.append(loss)
    
    dw, db = calculate_gradients(train_X, train_y, y_hat)
    w -= lr * dw
    b -= lr * db

    if epoch % 100 == 0:
        print(f"Epoch {epoch}: Loss = {loss:.4f}")

def predict(X, w, b, threshold = 0.5):
    y_hat = forward(X, w, b)
    return (y_hat >= threshold).astype(int)

y_prediction_train = predict(train_X, w, b)
y_prediction_test = predict(test_X, w, b)

train_accuracy = np.mean(y_prediction_train == train_y)
test_accuracy = np.mean(y_prediction_test == test_y)

print(f"Train Accuracy: {train_accuracy}")
print(f"Test Accuracy: {test_accuracy}")

plt.plot(loss_history)
plt.xlabel("Epochs")
plt.ylabel("Binary Cross Entropy Loss")
plt.title("Training Loss Curve")
plt.show()

def plot_decision_boundary(X, y, w, b):
    x_min, x_max = X[:,0].min() - 0.5, X[:,0].max() + 0.5
    y_min, y_max = X[:,1].min() - 0.5, X[:,1].max() + 0.5
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 200),
                         np.linspace(y_min, y_max, 200))
    grid = np.c_[xx.ravel(), yy.ravel()]
    probs = forward(grid, w, b).reshape(xx.shape)

    plt.contourf(xx, yy, probs, levels=[0,0.5,1], cmap='bwr', alpha=0.3)
    plt.scatter(X[:,0], X[:,1], c=y, cmap='bwr', edgecolors='k')
    plt.title("Decision Boundary")
    plt.show()

plot_decision_boundary(X, y, w, b)
