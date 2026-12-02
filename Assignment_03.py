import numpy as np
from data import load_split
from svm import SVM

np.random.seed(42)

X_train, y_train = load_split("train")
X_test, y_test = load_split("test")
print("Train:", X_train.shape, "| Test:", X_test.shape)
print("Train NORMAL/PNEUMONIA:", (y_train == -1).sum(), (y_train == 1).sum())

model = SVM(C=1.0, epochs=100, learning_rate=1e-4)
model.fit(X_train, y_train)

print("--Kết quả trên tập test:")
for k, v in model.evaluate(X_test, y_test).items():
    print(f"{k}: {v:.4f}")