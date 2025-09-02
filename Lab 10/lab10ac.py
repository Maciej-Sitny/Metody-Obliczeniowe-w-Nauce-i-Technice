import numpy as np
import matplotlib.pyplot as plt

# Parametry modelu
alpha1 = 1.0
beta1 = 0.1
alpha2 = 0.5
beta2 = 0.02

# Warunki początkowe
x0 = 20.0
y0 = 20.0
t0 = 0.0
t_end = 80.0
h = 0.1
n_steps = int((t_end - t0) / h) + 1
t = np.linspace(t0, t_end, n_steps)

# Funkcja niezmiennika
def H(x, y):
    return beta2 * x + beta1 * y - alpha2 * np.log(x) - alpha1 * np.log(y)

# Układ równań
def fx(x, y):
    return x * (alpha1 - beta1 * y)

def fy(x, y):
    return y * (-alpha2 + beta2 * x)

# Metoda Eulera jawna
def euler_explicit():
    x = np.zeros(n_steps)
    y = np.zeros(n_steps)
    x[0], y[0] = x0, y0
    for i in range(n_steps - 1):
        x[i+1] = x[i] + h * fx(x[i], y[i])
        y[i+1] = y[i] + h * fy(x[i], y[i])
    return x, y

# Metoda Eulera niejawna (iteracyjna)
def euler_implicit():
    x = np.zeros(n_steps)
    y = np.zeros(n_steps)
    x[0], y[0] = x0, y0
    for i in range(n_steps - 1):
        # jedna iteracja Newtona
        x_guess, y_guess = x[i], y[i]
        for _ in range(5):
            x_guess = x[i] / (1 - h * (alpha1 - beta1 * y_guess))
            y_guess = y[i] / (1 - h * (-alpha2 + beta2 * x_guess))
        x[i+1], y[i+1] = x_guess, y_guess
    return x, y

# Metoda Eulera półjawna
def euler_semi_implicit():
    x = np.zeros(n_steps)
    y = np.zeros(n_steps)
    x[0], y[0] = x0, y0
    for i in range(n_steps - 1):
        # Najpierw y przybliżone jawnie
        y_next = y[i] + h * fy(x[i], y[i])
        x[i+1] = x[i] + h * fx(x[i], y_next)
        y[i+1] = y_next
    return x, y

# Metoda RK4
def rk4():
    x = np.zeros(n_steps)
    y = np.zeros(n_steps)
    x[0], y[0] = x0, y0
    for i in range(n_steps - 1):
        k1x = fx(x[i], y[i])
        k1y = fy(x[i], y[i])

        k2x = fx(x[i] + h/2 * k1x, y[i] + h/2 * k1y)
        k2y = fy(x[i] + h/2 * k1x, y[i] + h/2 * k1y)

        k3x = fx(x[i] + h/2 * k2x, y[i] + h/2 * k2y)
        k3y = fy(x[i] + h/2 * k2x, y[i] + h/2 * k2y)

        k4x = fx(x[i] + h * k3x, y[i] + h * k3y)
        k4y = fy(x[i] + h * k3x, y[i] + h * k3y)

        x[i+1] = x[i] + (h / 6) * (k1x + 2 * k2x + 2 * k3x + k4x)
        y[i+1] = y[i] + (h / 6) * (k1y + 2 * k2y + 2 * k3y + k4y)
    return x, y

# Oblicz trajektorie
x_exp, y_exp = euler_explicit()
x_imp, y_imp = euler_implicit()
x_semi, y_semi = euler_semi_implicit()
x_rk4, y_rk4 = rk4()

# Oblicz niezmiennik H
H_exp = H(x_exp, y_exp)
H_imp = H(x_imp, y_imp)
H_semi = H(x_semi, y_semi)
H_rk4 = H(x_rk4, y_rk4)

# Wykres H(x, y) dla wszystkich metod
plt.figure(figsize=(12, 6))
plt.plot(t, H_exp, label='Euler jawny', linestyle='--')
plt.plot(t, H_imp, label='Euler niejawny', linestyle='-.')
plt.plot(t, H_semi, label='Euler półjawny', linestyle=':')
plt.plot(t, H_rk4, label='RK4', linewidth=2)
plt.xlabel("Czas t")
plt.ylabel("H(x, y)")
plt.title("Porównanie zachowania niezmiennika H(x, y) przez różne metody")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# Funkcja sprawdzająca, czy wartości osiągają 0
def check_and_show_values(x, y, method_name):
    min_x = np.min(x)
    min_y = np.min(y)
    print(f"Metoda: {method_name}")
    print(f"Minimalna wartość x: {min_x}")
    print(f"Minimalna wartość y: {min_y}")
    if min_x <= 0 or min_y <= 0:
        print("Wartości osiągają 0 lub mniej.\n")
    else:
        print("Wartości nie osiągają 0.\n")

check_and_show_values(x_exp, y_exp, "Euler jawny")




# Wykres trajektorii x(t) i y(t) dla wszystkich metod

plt.figure(figsize=(14, 6))

# x(t) dla każdej metody
plt.subplot(1, 2, 1)
plt.plot(t, x_exp, label='Euler jawny', linestyle='--')
plt.plot(t, x_imp, label='Euler niejawny', linestyle='-.')
plt.plot(t, x_semi, label='Euler półjawny', linestyle=':')
plt.plot(t, x_rk4, label='RK4', linewidth=2)
plt.xlabel("Czas t")
plt.ylabel("x(t)")
plt.title("Porównanie x(t) dla różnych metod")
plt.legend()
plt.grid(True)

# y(t) dla każdej metody
plt.subplot(1, 2, 2)
plt.plot(t, y_exp, label='Euler jawny', linestyle='--')
plt.plot(t, y_imp, label='Euler niejawny', linestyle='-.')
plt.plot(t, y_semi, label='Euler półjawny', linestyle=':')
plt.plot(t, y_rk4, label='RK4', linewidth=2)
plt.xlabel("Czas t")
plt.ylabel("y(t)")
plt.title("Porównanie y(t) dla różnych metod")
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.show()


plt.figure(figsize=(8, 6))
plt.plot(x_exp, y_exp, label='Euler jawny', linestyle='--')
plt.plot(x_imp, y_imp, label='Euler niejawny', linestyle='-.')
plt.plot(x_semi, y_semi, label='Euler półjawny', linestyle=':')
plt.plot(x_rk4, y_rk4, label='RK4', linewidth=2)
plt.xlabel("Ofiary (x)")
plt.ylabel("Drapieżcy (y)")
plt.title("Porównanie wykresów fazowych dla różnych metod")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()