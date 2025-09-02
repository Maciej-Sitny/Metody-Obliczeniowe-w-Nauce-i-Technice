import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import trapezoid, simpson
from math import pi

def f(x):
    return 4 / (1 + x**2)


def midpoint_rule(f, a, b, n):
    h = (b - a) / n
    midpoints = a + h * (np.arange(n) + 0.5)
    return h * np.sum(f(midpoints))

m_values = range(1, 26)


errors_midpoint = []
errors_trapz = []
errors_simps = []
n_values = []


for m in m_values:
    n = 2**m
    x = np.linspace(0, 1, n + 1)
    fx = f(x)


    integral_midpoint = midpoint_rule(f, 0, 1, n)
    integral_trapz = trapezoid(fx, x)
    integral_simps = simpson(fx, x)


    errors_midpoint.append(abs(integral_midpoint - pi))
    errors_trapz.append(abs(integral_trapz - pi))
    errors_simps.append(abs(integral_simps - pi))


    n_values.append(n + 1)


plt.figure(figsize=(10, 6))
plt.loglog(n_values, errors_midpoint, label='Reguła punktu środkowego', marker="o")
plt.loglog(n_values, errors_trapz, label='Metoda trapezów', marker="o")
plt.loglog(n_values, errors_simps, label='Metoda Simpsona', marker="o")

plt.xlabel('Liczba punktów (n + 1)')
plt.ylabel('Błąd bezwzględny')
plt.title('Porównanie metod numerycznego całkowania (skala log-log)')
plt.legend()
plt.grid(True, which='both', linestyle='--')
plt.tight_layout()
plt.show()



# Obliczanie i wypisywanie rzędów zbieżności dla każdego m
def compute_and_print_convergence_orders(errors, h_vals, method_name):
    print(f"Rzędy zbieżności dla metody: {method_name}")
    for i in range(1, len(errors)):
        e1, e2 = errors[i-1], errors[i]
        h1, h2 = h_vals[i-1], h_vals[i]
        order = np.log(e1 / e2) / np.log(h1 / h2)
        print(f"m={m_range_convergence[i]}: rząd zbieżności = {order:.7f}")

# Wybieramy zakres m, gdzie błąd jeszcze maleje "ładnie"
m_range_convergence = range(2, 8)
h_vals = [1 / (2**m) for m in m_range_convergence]
errors_m = [errors_midpoint[m-1] for m in m_range_convergence]
errors_t = [errors_trapz[m-1] for m in m_range_convergence]
errors_s = [errors_simps[m-1] for m in m_range_convergence]

# Obliczanie i wypisywanie rzędów zbieżności
compute_and_print_convergence_orders(errors_m, h_vals, "Midpoint")
compute_and_print_convergence_orders(errors_t, h_vals, "Trapezy")
compute_and_print_convergence_orders(errors_s, h_vals, "Simpson")




def find_h_min(errors, m_values):
    for i in range(1, len(errors)):
        if errors[i] >= errors[i-1]:
            h_min = 1 / (2**m_values[i-1])
            return h_min, m_values[i-1]
    return None, None  # jeśli cały czas maleje

h_mid, m_mid = find_h_min(errors_midpoint, list(m_values))
h_trapz, m_trapz = find_h_min(errors_trapz, list(m_values))
h_simps, m_simps = find_h_min(errors_simps, list(m_values))

print("h_min (najmniejszy krok przy którym jeszcze działa dobrze):")
print(f"Midpoint:     h = {h_mid:.2e}, m = {m_mid}")
print(f"Trapezoidal:  h = {h_trapz:.2e}, m = {m_trapz}")
print(f"Simpson's:    h = {h_simps:.2e}, m = {m_simps}")

