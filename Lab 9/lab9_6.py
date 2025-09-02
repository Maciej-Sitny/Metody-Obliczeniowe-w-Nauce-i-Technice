import numpy as np
import matplotlib.pyplot as plt

# Dokładne rozwiązanie
def exact_solution(t, alpha):
    return t**alpha

# Funkcja pochodna f(t, y) = alpha * t^(alpha - 1)
def f(t, alpha):
    return alpha * t**(alpha - 1)

# Metoda Eulera
def euler_method(alpha, h, T=1.0):
    N = int(T/h)
    t = np.linspace(0, T, N+1)
    y = np.zeros(N+1)
    for n in range(N):
        y[n+1] = y[n] + h * f(t[n], alpha)
    return t, y

# Błąd globalny
def compute_error(alpha, h, T=1.0):
    t, y_num = euler_method(alpha, h, T)
    y_true = exact_solution(t, alpha)
    error = np.abs(y_num[-1] - y_true[-1])
    return error

# Empiryczny rząd zbieżności
def empirical_order(errors, hs):
    orders = []
    for i in range(1, len(hs)):
        e1, e2 = errors[i-1], errors[i]
        h1, h2 = hs[i-1], hs[i]
        order = np.log(e1/e2) / np.log(h1/h2)
        orders.append(order)
    return orders

alphas = [2.5, 1.5, 1.1]
hs = [0.2, 0.1, 0.05]

for alpha in alphas:
    print(f"\nAlpha = {alpha}")
    errors = [compute_error(alpha, h) for h in hs]
    orders = empirical_order(errors, hs)
    for h, err in zip(hs, errors):
        print(f"h = {h:>4}: error = {err:.5e}")
    for i, order in enumerate(orders):
        print(f"EOC between h = {hs[i]} and {hs[i+1]}: {order:.3f}")

    # Wykres porównania
    t, y_euler = euler_method(alpha, hs[-1])
    y_exact = exact_solution(t, alpha)
    plt.plot(t, y_exact, label="Dokładne", linewidth=2)
    plt.plot(t, y_euler, '--', label="Euler", linewidth=2)
    plt.title(f"Porównanie rozwiązań dla alpha = {alpha}")
    plt.xlabel("t")
    plt.ylabel("y(t)")
    plt.legend()
    plt.grid(True)
    plt.show()