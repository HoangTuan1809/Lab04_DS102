import numpy as np
from sklearn.metrics import precision_score, recall_score, f1_score
from tqdm import tqdm


class SVM:
    def __init__(self, C: float = 1.0, epochs: int = 100, learning_rate: float = 1e-4):
        self.W = None
        self.b = np.float32(0.0)
        self.C = np.float32(C)
        self.epochs = epochs
        self.learning_rate = np.float32(learning_rate)

    def fit(self, X: np.ndarray, y: np.ndarray):
        N, d = X.shape
        self.W = np.zeros((d,), dtype=np.float32)
        self.b = np.float32(0.0)

        for epoch in range(self.epochs):
            indices = np.random.permutation(N)
            pbar = tqdm(indices, desc=f'Epoch {epoch + 1}/{self.epochs}')

            for i in pbar:
                X_i = X[i]
                a_i = np.float32(y[i])

                # Forward
                z_i = np.dot(X_i, self.W) + self.b

                # Backward
                if a_i * z_i >= 1.0:
                    delta_W = self.W
                    delta_b = np.float32(0.0)
                else:
                    delta_W = self.W - (self.C * a_i) * X_i
                    delta_b = -self.C * a_i

                self.W -= self.learning_rate * delta_W
                self.b -= self.learning_rate * delta_b

                loss = self.loss_fn(a_i, z_i)
                pbar.set_postfix({'loss': f'{loss:.4f}'})

    def evaluate(self, X: np.ndarray, y_true: np.ndarray):
        y_predict = self.predict(X)

        precision = precision_score(y_true, y_predict, zero_division=0)
        recall = recall_score(y_true, y_predict, zero_division=0)
        f1 = f1_score(y_true, y_predict, zero_division=0)

        return {
            'Precision': precision,
            'Recall': recall,
            'F1-score': f1,
        }

    def loss_fn(self, y_true, y_score):
        hinge = np.maximum(0.0, 1.0 - y_true * y_score)
        return 0.5 * np.dot(self.W, self.W) + self.C * np.sum(hinge)

    def predict(self, X: np.ndarray):
        z = X @ self.W + self.b
        return np.where(z >= 0, 1, -1)