import numpy as np
import matplotlib.pyplot as plt

# funkcja celu (F)
def objective(X, R, lambda1, lambda2, epsilon):
    n = X.shape[0] - 1
    k = R.shape[0]
    cost = 0
    #unikanie przeszkód
    for i in range(n + 1):
        for j in range(k):
            dist_sq = np.sum((X[i] - R[j]) ** 2)
            cost += lambda1 / (epsilon + dist_sq)

    #długość ścieżki
    for i in range(n):
        cost += lambda2 * np.sum((X[i+1] - X[i]) ** 2)

    return cost

# Gradient funkcji celu
def gradient(X, R, lambda1, lambda2, epsilon):
    n = X.shape[0] - 1
    k = R.shape[0]
    grad = np.zeros_like(X)

    for i in range(1, n):  # pomijamy x(0) i x(n)
        #przeszkody
        for j in range(k):
            diff = X[i] - R[j]
            norm_sq = np.sum(diff ** 2)
            grad[i] += -2 * lambda1 * diff / (epsilon + norm_sq) ** 2

        #długość ścieżki
        grad[i] += 2 * lambda2 * (2 * X[i] - X[i-1] - X[i+1])

    return grad

# Metoda złotego podziału
def golden_section_search(phi, a, b, tol=1e-5, max_iter=50):
    rho = (np.sqrt(5) - 1) / 2
    c = b - rho * (b - a)
    d = a + rho * (b - a)
    fc = phi(c)
    fd = phi(d)

    for _ in range(max_iter):
        if abs(b - a) < tol:
            break
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - rho * (b - a)
            fc = phi(c)
        else:
            a, c, fc = c, d, fd
            d = a + rho * (b - a)
            fd = phi(d)

    return (a + b) / 2

# Gradient Descent ze złotym podziałem
def gradient_descent(X_init, R, lambda1, lambda2, epsilon, max_iter=100, tol=1e-5):
    X = X_init.copy()

    for _ in range(max_iter):
        grad = gradient(X, R, lambda1, lambda2, epsilon)
        direction = -grad

        def phi(alpha):
            return objective(X + alpha * direction, R, lambda1, lambda2, epsilon)

        alpha_opt = golden_section_search(phi, 0, 1)
        X_new = X + alpha_opt * direction

        if np.linalg.norm(X_new - X) < tol:
            break

        X = X_new

    return X




# Ustawienie ziarna dla powtarzalności
np.random.seed(51)

# Parametry
n = 20
k = 50
lambda1 = 1
lambda2 = 1
epsilon = 1e-13
max_iter = 400

# Punkty początkowy i końcowy
x_start = np.array([0, 0])
x_end = np.array([20, 20])

# Generowanie przeszkód
R = np.random.uniform(0, 20, size=(k, 2))


np.random.seed(5)

# Losowe inicjalizacje punktów wewnętrznych
def initialize_path(n, x_start, x_end):
    X = np.zeros((n + 1, 2))
    X[0] = x_start
    X[-1] = x_end
    X[1:-1] = np.random.uniform(0, 20, size=(n - 1, 2))
    return X

# Gradient Descent z wyzerowaniem gradientu dla x(0) i x(n)
def gradient_descent_fixed(X_init, R, lambda1, lambda2, epsilon, max_iter=400, tol=1e-5):
    X = X_init.copy()
    F_values = []

    for _ in range(max_iter):
        grad = gradient(X, R, lambda1, lambda2, epsilon)
        grad[0] = 0  # wyzerowanie gradientu dla x(0)
        grad[-1] = 0  # wyzerowanie gradientu dla x(n)
        direction = -grad

        def phi(alpha):
            return objective(X + alpha * direction, R, lambda1, lambda2, epsilon)

        alpha_opt = golden_section_search(phi, 0, 1)
        X_new = X + alpha_opt * direction
        F_values.append(objective(X_new, R, lambda1, lambda2, epsilon))

        if np.linalg.norm(X_new - X) < tol:
            break

        X = X_new

    return X, F_values

# Obliczenia dla 5 losowych inicjalizacji
paths = []
F_histories = []

for i in range(5):
    X_init = initialize_path(n, x_start, x_end)
    X_opt, F_values = gradient_descent_fixed(X_init, R, lambda1, lambda2, epsilon, max_iter)
    paths.append(X_opt)
    F_histories.append(F_values)


# Wykres wartości funkcji celu dla wszystkich inicjalizacji
plt.figure(figsize=(10, 5))
for i, F_values in enumerate(F_histories):
    plt.plot(F_values, label=f"Inicjalizacja {i+1}")
plt.xlabel("Iteracja")
plt.ylabel("Wartość funkcji celu F")
plt.title("Wartość funkcji celu w zależności od iteracji dla wszystkich inicjalizacji")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()

# Wykres ścieżek dla wszystkich inicjalizacji
plt.figure(figsize=(10, 10))
plt.scatter(R[:, 0], R[:, 1], c='red', label="Przeszkody")
for i, path in enumerate(paths):
    plt.plot(path[:, 0], path[:, 1], '-o', label=f"Ścieżka {i+1}")
plt.scatter([x_start[0], x_end[0]], [x_start[1], x_end[1]], c='blue', label="Punkty start/koniec")
plt.xlabel("x")
plt.ylabel("y")
plt.title("Najkrótsze ścieżki robota dla wszystkich inicjalizacji")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()