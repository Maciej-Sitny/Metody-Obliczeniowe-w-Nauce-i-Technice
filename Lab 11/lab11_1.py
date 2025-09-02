import numpy as np
import pandas as pd
from time import time
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

def load_data(path):
    df = pd.read_csv(path, header=None)
    df.columns = ['id', 'label'] + [f'x{i}' for i in range(1, 31)]
    df['label'] = df['label'].map({'M': 1, 'B': 0})
    X = df.iloc[:, 2:].values
    y = df['label'].values
    return X, y

X_train, y_train = load_data('./dataset/breast-cancer-train.dat')
X_val, y_val = load_data('./dataset/breast-cancer-validate.dat')

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_val = scaler.transform(X_val)


def least_squares_direct(X, y):
    return np.linalg.inv(X.T @ X) @ X.T @ y


def gradient_descent(X, y, learning_rate, tol=1e-8, max_iter=1000):
    w = np.zeros(X.shape[1])
    for i in range(max_iter):
        gradient = 2 * X.T @ (X @ w - y)
        w_new = w - learning_rate * gradient
        if np.linalg.norm(w_new - w) < tol:
            break
        w = w_new
    return w


def predict(X, w):
    y_pred = X @ w
    return (y_pred >= 0.5).astype(int)


def calculate_learning_rate(X):
    # macierz A^T * A
    ATA = X.T @ X

    #wartości własne macierzy A^T * A
    eigenvalues = np.linalg.eigvalsh(ATA)

    #największa wartość własna
    lambda_max = np.max(eigenvalues)

    learning_rate = 1 / lambda_max
    return learning_rate

#metoda najmniejszych kwadratów
start_ls = time()
w_ls = least_squares_direct(X_train, y_train)
end_ls = time()

# metoda gradientu prostego
start_gd = time()
w_gd = gradient_descent(X_train, y_train, calculate_learning_rate(X_train))
end_gd = time()

#ewaluacja
y_pred_gd = predict(X_val, w_gd)
acc_gd = accuracy_score(y_val, y_pred_gd)

y_pred_ls = predict(X_val, w_ls)
acc_ls = accuracy_score(y_val, y_pred_ls)


print("=== Porównanie metod ===")
print(f"Gradient Descent   - Accuracy: {acc_gd:.4f}, Time: {end_gd - start_gd:.4f} s")
print(f"Least Squares      - Accuracy: {acc_ls:.4f}, Time: {end_ls - start_ls:.4f} s")