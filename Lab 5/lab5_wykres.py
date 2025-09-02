import numpy as np
from scipy.integrate import quad
from numpy.polynomial.chebyshev import Chebyshev
import matplotlib.pyplot as plt
# Funkcja do aproksymacji (przekształcona)
def f_trans(t):
    return np.sqrt(1 + t)

# Waga Czebyszewa
def weight(t):
    return 1 / np.sqrt(1 - t**2)

# Iloczyn skalarny z wagą
def cheb_coef(k):
    T_k = lambda t: np.cos(k * np.arccos(t))  # T_k(t)
    integrand = lambda t: f_trans(t) * T_k(t) * weight(t)
    coeff, _ = quad(integrand, -1, 1)
    if k == 0:
        return coeff / np.pi
    else:
        return coeff * 2 / np.pi

# Współczynniki
a0 = cheb_coef(0)
a1 = cheb_coef(1)
a2 = cheb_coef(2)

# Wielomian Czebyszewa w postaci funkcji (na [-1, 1])
P_cheb = Chebyshev([a0, a1, a2])

# Przekształcenie do x ∈ [0,2]
def P(x):
    t = x - 1
    return P_cheb(t)




x_vals = np.linspace(0, 2, 500)
f_vals = np.sqrt(x_vals)
p_vals = P(x_vals)

plt.plot(x_vals, f_vals, label='sqrt(x)', linewidth=2)
plt.plot(x_vals, p_vals, label='Aproksymacja Czebyszewa', linestyle='--')
plt.legend()
plt.title("Aproksymacja średniokwadratowa sqrt(x) wielomianem Czebyszewa")
plt.grid(True)
plt.show()
