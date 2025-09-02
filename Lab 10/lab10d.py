import numpy as np
import matplotlib.pyplot as plt

# Parametry
alpha1 = 1.0
beta1 = 0.1
alpha2 = 0.5
beta2 = 0.02

# Warunki początkowe
x0 = 20
y0 = 20

# Czas
t0 = 0
t_end = 80
h = 0.1  # krok czasowy
N = int((t_end - t0) / h)

# Inicjalizacja tablic
t = np.linspace(t0, t_end, N+1)
x = np.zeros(N+1)
y = np.zeros(N+1)
x[0] = x0
y[0] = y0

# Pętla Eulera
for k in range(N):
    x[k+1] = x[k] + h * (x[k] * (alpha1 - beta1 * y[k]))
    y[k+1] = y[k] + h * (y[k] * (-alpha2 + beta2 * x[k]))

# Wykres
plt.figure(figsize=(12, 5))

# Wykres x(t) i y(t)
plt.subplot(1, 2, 1)
plt.plot(t, x, label="Ofiary (x)")
plt.plot(t, y, label="Drapieżcy (y)")
plt.xlabel("Czas t")
plt.ylabel("Gęstość")
plt.title("Dynamika populacji metodą Eulera")
plt.legend()
plt.grid()

# Wykres fazowy
plt.subplot(1, 2, 2)
plt.plot(x, y)
plt.xlabel("Ofiary (x)")
plt.ylabel("Drapieżcy (y)")
plt.title("Portret fazowy")
plt.grid()

plt.tight_layout()
plt.show()
