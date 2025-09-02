import numpy as np
import matplotlib.pyplot as plt

# Funkcje iteracyjne
phi = [
    lambda x: (x**2 + 2)/3,
    lambda x: np.sqrt(3*x - 2),
    lambda x: 3 - 2/x,
    lambda x: (x**2 - 2)/(2*x - 3)
]

# Nazwy metod
labels = [r'$\varphi_1$', r'$\varphi_2$', r'$\varphi_3$', r'$\varphi_4$']

x_star = 2  # dokładny pierwiastek
x0 = 2.5    # początkowe przybliżenie
n = 10      # liczba iteracji

errors_all = []

for i, f in enumerate(phi):
    x_vals = [x0]
    epsilons = [abs(x0 - x_star)]
    for k in range(n):
        try:
            x_next = f(x_vals[-1])
            x_vals.append(x_next)
            epsilons.append(abs(x_next - x_star))
        except:
            break
    errors_all.append(epsilons)

# Rysunek 1: wszystkie metody
plt.figure(figsize=(10, 6))
for i, eps in enumerate(errors_all):
    plt.semilogy(range(len(eps)), eps, marker='o', label=labels[i])
plt.xlabel('Numer iteracji')
plt.ylabel('Błąd bezwzględny (log)')
plt.title('Zbieżność wszystkich metod iteracyjnych')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# Rysunek 2: tylko metody zbieżne (φ2, φ3, φ4)
plt.figure(figsize=(10, 6))
for i in [1, 2, 3]:  # indeksy φ2, φ3, φ4
    eps = errors_all[i]
    plt.semilogy(range(len(eps)), eps, marker='o', label=labels[i])
plt.xlabel('Numer iteracji')
plt.ylabel('Błąd bezwzględny (log)')
plt.title('Zbieżność tylko metod zbieżnych')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
