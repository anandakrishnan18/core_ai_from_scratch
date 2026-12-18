#This file will split the data into training, validation and testing datasets.
import numpy as np
from sklearn.model_selection import train_test_split

data = np.loadtxt("data_banknote_authentication.txt", delimiter=",")  # (1372, 5)
X = data[:, :4]                # (1372, 4) features
y = data[:, 4].reshape(-1, 1)  # (1372, 1) labels, 0 or 1

# Set aside the test set, then split the rest into train and validation
X_rest, X_test, y_rest, y_test = train_test_split(
    X, y, test_size=206, stratify=y, random_state=42)
X_train, X_val, y_train, y_val = train_test_split(
    X_rest, y_rest, test_size=206, stratify=y_rest, random_state=42)

for name, labels in [("train", y_train), ("val", y_val), ("test", y_test)]:
    print(name, labels.shape, "fraction of class 1:", labels.mean().round(3))

# Learn the scaling from the training set only
mean = X_train.mean(axis=0, keepdims=True)  # (1, 4)
std = X_train.std(axis=0, keepdims=True)    # (1, 4)

# Apply the same scaling to all three sets
X_train = (X_train - mean) / std  # (960, 4)
X_val = (X_val - mean) / std      # (206, 4)
X_test = (X_test - mean) / std    # (206, 4)

for name, features in [("train", X_train), ("val", X_val), ("test", X_test)]:
    print(name, "mean:", features.mean(axis=0).round(2),
          "std:", features.std(axis=0).round(2))
