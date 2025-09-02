import numpy as np

# Definicja funkcji F oraz jej jacobianu J dla układu równań
def F(x):
    x1, x2 = x
    return np.array([
        x1**2 + x2**2 - 1,
        x1**2 - x2
    ])

def J(x):
    x1, x2 = x
    return np.array([
        [2*x1, 2*x2],
        [2*x1, -1]
    ])

x = np.array([1.0, 1.0])

# Kryterium zbieżności i maksymalna liczba iteracji
tol = 1e-12
max_iter = 20

# Iteracja Newtona
for i in range(max_iter):
    delta = np.linalg.solve(J(x), F(x))
    x = x - delta
    if np.linalg.norm(delta) < tol:
        break


x_exact = np.array([np.sqrt(np.sqrt(5) / 2 - 0.5), np.sqrt(5) / 2 - 0.5])

print(np.abs(x[0] - x_exact[0]))
print(np.abs(x[1] - x_exact[1]))
print((np.abs(x[0] - x_exact[0])) / x_exact[0])
print((np.abs(x[1] - x_exact[1])) / x_exact[1])
