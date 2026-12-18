import numpy as np
from data import X_train, y_train
from model import init_params, forward, compute_loss

W, b = init_params(X_train.shape[1])
A = forward(X_train, W, b)      # (960, 1)
loss = compute_loss(A, y_train)

print("initial loss:", round(float(loss), 4))
print("ln(2) =", round(float(np.log(2)), 4))