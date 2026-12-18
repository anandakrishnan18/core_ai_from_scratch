import numpy as np
from data import X_train, y_train
from model import forward, compute_loss, backward

rng = np.random.default_rng(1)
W = rng.normal(0, 1, size=(4, 1))   # (4, 1)
b = np.full((1, 1), 0.3)            # (1, 1)

A = forward(X_train, W, b)
dW, db = backward(X_train, A, y_train)

eps = 1e-5

num_dW = np.zeros_like(W)           # (4, 1)
for i in range(W.shape[0]):
    W_plus, W_minus = W.copy(), W.copy()
    W_plus[i, 0] += eps
    W_minus[i, 0] -= eps
    loss_plus = compute_loss(forward(X_train, W_plus, b), y_train)
    loss_minus = compute_loss(forward(X_train, W_minus, b), y_train)
    num_dW[i, 0] = (loss_plus - loss_minus) / (2 * eps)

loss_plus = compute_loss(forward(X_train, W, b + eps), y_train)
loss_minus = compute_loss(forward(X_train, W, b - eps), y_train)
num_db = (loss_plus - loss_minus) / (2 * eps)

print("analytic dW:", dW.ravel().round(6))
print("numeric  dW:", num_dW.ravel().round(6))
print("max diff dW:", np.abs(dW - num_dW).max())
print("analytic db:", float(db), " numeric db:", round(float(num_db), 6))