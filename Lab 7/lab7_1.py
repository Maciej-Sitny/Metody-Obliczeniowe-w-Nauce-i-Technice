import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import quad, quad_vec
import matplotlib.pyplot as plt

# Funkcja podcałkowa
def f(x):
    return 4 / (1 + x**2)

# Wartość dokładna
true_value = np.pi

# Zakres tolerancji
tolerances = np.logspace(0, -14, 15)

# Wyniki
nevals_gk = []
errors_gk = []

# Metoda Gaussa-Kronroda (quad_vec)
for tol in tolerances:
    output = quad_vec(f, 0, 1, epsabs=tol, epsrel=tol, quadrature='gk21', full_output=True)
    result = output[0]
    neval = output[2].neval
    rel_error = abs(result - true_value) / true_value
    print(f"tol={tol:.1e}, błąd względny={rel_error:.2e}, neval={neval}")
    nevals_gk.append(neval)
    errors_gk.append(rel_error)
    print(f"tol={tol:.1e}, neval={neval}, error={rel_error:.1e}")

print(errors_gk)
# Prosta adaptacyjna metoda trapezów
def trapezoidal_adaptive(f, a, b, tolerance):
    value, error, info = quad_vec(f, a, b, epsabs=tolerance, quadrature='trapezoid', full_output=True)
    return value, info.neval

nevals_trap = []
errors_trap = []

for tol in tolerances:
    val, neval = trapezoidal_adaptive(f, 0, 1, tol)
    nevals_trap.append(neval)
    rel_error = abs(val - true_value) / true_value
    errors_trap.append(rel_error)
    # print(rel_error)

# Wykres
plt.figure(figsize=(10, 6))
plt.loglog(nevals_trap, errors_trap, 's-', label='Adaptacyjne trapezy', color='orange')
plt.xlabel('Liczba wywołań funkcji')
plt.ylabel('Błąd względny')
plt.ylim(1e-16, 2)
plt.title('Adaptacyjna metoda trapezów')
plt.grid(True, which='both', ls='--')
plt.legend()
plt.tight_layout()
plt.show()



# Wykres dla metody Gaussa-Kronroda
plt.figure(figsize=(10, 6))
plt.plot(nevals_gk, errors_gk, 'o-', label='Gauss-Kronrod (quad_vec)')
plt.xlabel('Liczba wywołań funkcji')
plt.ylabel('Błąd względny')
plt.title('Metoda Gaussa-Kronroda')
plt.grid(True, which='both', ls='--')
plt.legend()
plt.tight_layout()
plt.show()

print(len(nevals_gk), len(errors_gk))