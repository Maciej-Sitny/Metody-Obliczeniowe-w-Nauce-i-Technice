import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import trapezoid, simpson, quad_vec
from numpy.polynomial.legendre import leggauss

SMALL_CONST = 10 ** -13 # bo logarytm nie jest określony w zerze


def f(x):
        return (1 / ((x - 0.3)**2 + 0.001)) + (1 / ((x - 0.9)**2 + 0.004)) - 6

real_value = (1/np.sqrt(0.001)) * (np.arctan(0.7 / np.sqrt(0.001)) + np.arctan((0.3 / np.sqrt(0.001)))) + (1/np.sqrt(0.004)) * (np.arctan(0.1 / np.sqrt(0.004)) + np.arctan(0.9 / np.sqrt(0.004))) - 6

# Metody: Midpoint, Trapez, Simpson
m_vals = range(1, 26)
errors_mid, errors_trap, errors_simps, n_vals = [], [], [], []

def midpoint_rule(f, a, b, n):
    h = (b - a) / n
    midpoints = a + h * (np.arange(n) + 0.5)
    return h * np.sum(f(midpoints))

for m in m_vals:
    n = 2**m
    h = 1/n
    x = np.linspace(0, 1, n+1)
    fx = f(x)

    I_mid = midpoint_rule(f, 0, 1, n)
    I_trap = trapezoid(fx, x)
    I_simp = simpson(fx, x)

    errors_mid.append(abs(I_mid - real_value))
    errors_trap.append(abs(I_trap - real_value))
    errors_simps.append(abs(I_simp - real_value))
    n_vals.append(n+1)  # liczba wywołań funkcji

# Gauss-Legendre
n_gauss = np.arange(2, 100)
errors_gauss = []

for n in n_gauss:
    xg, wg = leggauss(n)
    x_mapped = 0.5 * xg + 0.5
    w_mapped = 0.5 * wg
    I_gauss = np.sum(w_mapped * f(x_mapped))
    errors_gauss.append(abs(I_gauss - real_value))

# Gauss-Kronrod i adaptacyjne trapezy
tolerances = np.logspace(0, -14, 15)
nevals_gk, errors_gk = [], []
nevals_trap, errors_trap_adaptive = [], []

for tol in tolerances:
    output = quad_vec(f, 0, 1, epsabs=tol, epsrel=tol, quadrature='gk21', full_output=True)
    result = output[1]
    neval = output[2].neval
    nevals_gk.append(neval)
    errors_gk.append(abs(result - real_value))

    value, error, info = quad_vec(f, 0, 1, epsabs=tol, quadrature='trapezoid', full_output=True)
    nevals_trap.append(info.neval)
    errors_trap_adaptive.append(abs(value - real_value))


plt.figure(figsize=(12, 8))
plt.loglog(n_vals, errors_mid, label="Midpoint", marker='o', linewidth=1)
plt.loglog(n_vals, errors_trap, label="Trapezoid", marker='o', linewidth=1)
plt.loglog(n_vals, errors_simps, label="Simpson", marker='o', linewidth=1)
plt.loglog(n_gauss, errors_gauss, label="Gauss-Legendre", marker='o', linewidth=1)
plt.loglog(nevals_gk, errors_gk, 'o-', label='Gauss-Kronrod (quad_vec)', linewidth=1)
plt.loglog(nevals_trap, errors_trap_adaptive, 's-', label='Adaptacyjne trapezy', linewidth=1)

plt.xlabel("Liczba wywołań funkcji")
plt.ylabel("Błąd bezwzględny")
plt.title("Porównanie błędów metod całkowania numerycznego")
plt.grid(True, which="both", ls="--", alpha=0.5)
plt.legend()
plt.tight_layout()
plt.show()
