# ASSIGNMENT 4: SVM bằng sklearn + so sánh với SVM NumPy (Assignment 3)
import time
import numpy as np
from tqdm import tqdm
from sklearn.svm import SVC
from sklearn.metrics import precision_score, recall_score, f1_score
from data import load_split
from svm import SVM

C = 1.0
EPOCHS = 100
LR = 1e-4


def linear_gram(A, B, chunk=128, symmetric=False):
    # Dùng ma trận Gram tính từng khối nhỏ để tiết kiệm RAM
    G = np.empty((A.shape[0], B.shape[0]), dtype=np.float64)
    for i in tqdm(range(0, A.shape[0], chunk), desc="Tính ma trận Gram"):
        a = np.array(A[i:i + chunk])
        for j in range(i if symmetric else 0, B.shape[0], chunk):
            b = a if (symmetric and j == i) else np.array(B[j:j + chunk])
            blk = a @ b.T
            G[i:i + chunk, j:j + chunk] = blk
            if symmetric and j != i:
                G[j:j + chunk, i:i + chunk] = blk.T
    return G


def result(name, y_true, y_pred):
    return (name,
            precision_score(y_true, y_pred, zero_division=0),
            recall_score(y_true, y_pred, zero_division=0),
            f1_score(y_true, y_pred, zero_division=0))

if __name__ == "__main__":
    np.random.seed(42)
    X_train, y_train = load_split("train")
    X_test, y_test = load_split("test")
    res = []

    # SVM sử dụng Numpy tự cài đặt
    mine = SVM(C=C, epochs=EPOCHS, learning_rate=LR)
    mine.fit(X_train, y_train)
    res.append(result("SVM NumPy (SGD)", y_test, mine.predict(X_test)))

    # SVM Sklearn
    K_train = linear_gram(X_train, X_train, symmetric=True)
    sk = SVC(kernel="precomputed", C=C, cache_size=500)
    sk.fit(K_train, y_train)
    del K_train
    K_test = linear_gram(X_test, X_train)
    res.append(result("SVM sklearn (SVC linear)", y_test, sk.predict(K_test)))

    print(f"\n{'Model':<26}{'Precision':>10}{'Recall':>9}{'F1':>9}")
    for r in res:
        print(f"{r[0]:<26}{r[1]:>10.4f}{r[2]:>9.4f}{r[3]:>9.4f}")