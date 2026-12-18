import numpy as np

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def init_params(n_features, seed=0):
    rng = np.random.default_rng(seed)
    W = rng.normal(0, 0.01, size=(n_features, 1))  # (4, 1)
    b = np.zeros((1, 1))                           # (1, 1)
    return W, b

def forward(X, W, b):
    Z = X @ W + b      # (m, 4) @ (4, 1) + (1, 1) -> (m, 1)
    A = sigmoid(Z)     # (m, 1)
    return A

def compute_loss(A, y):
    eps = 1e-12
    A = np.clip(A, eps, 1 - eps)   # (m, 1)
    loss = -np.mean(y * np.log(A) + (1 - y) * np.log(1 - A))
    return loss

def backward(X, A, y):
    m = X.shape[0]
    dZ = (A - y) / m          # (m, 1)
    dW = X.T @ dZ             # (4, m) @ (m, 1) -> (4, 1)
    db = np.sum(dZ, keepdims=True)  # (1, 1)
    return dW, db