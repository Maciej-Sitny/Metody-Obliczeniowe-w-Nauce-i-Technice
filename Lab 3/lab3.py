import numpy as np
import matplotlib.pyplot as plt

years = np.array([1900, 1910, 1920, 1930, 1940, 1950, 1960, 1970, 1980])
population = np.array([76212168, 92228496, 106021537, 123202624, 132164569,
                       151325798, 179323175, 203302031, 226542199])

V1 = np.vander(years, increasing=True)

V2 = np.vander(years - 1900, increasing=True)

V3 = np.vander(years - 1940, increasing=True)

V4 = np.vander((years - 1940) / 40, increasing=True)

print("Macierz Vandermonde’a dla φj(t) = t^(j-1):\n", V1)
print("\nMacierz Vandermonde’a dla φj(t) = (t - 1900)^(j-1):\n", V2)
print("\nMacierz Vandermonde’a dla φj(t) = (t - 1940)^(j-1):\n", V3)
print("\nMacierz Vandermonde’a dla φj(t) = ((t - 1940) / 40)^(j-1):\n", V4)


cond_V1 = np.linalg.cond(V1)
cond_V2 = np.linalg.cond(V2)
cond_V3 = np.linalg.cond(V3)
cond_V4 = np.linalg.cond(V4)

print(f"Współczynnik uwarunkowania dla V1: {cond_V1:.4e}")
print(f"Współczynnik uwarunkowania dla V2 {cond_V2:.4e}")
print(f"Współczynnik uwarunkowania dla V3: {cond_V3:.4e}")
print(f"Współczynnik uwarunkowania dla V4: {cond_V4:4e}")




x = (years - 1940) / 40
coeffs = np.linalg.solve(V4, population)

def horner(x, coeffs):
    n = len(coeffs)
    result = coeffs[-1]
    for i in range(n - 2, -1, -1):
        result = result * x + coeffs[i]
    return result

x_plot = np.linspace((1900 - 1940) / 40, (1990 - 1940) / 40, 91)
y_plot = horner(x_plot, coeffs)

plt.figure(figsize=(10, 6))
plt.plot(x_plot * 40 + 1940, y_plot, label='Wielomian interpolacyjny', color='blue')
plt.scatter(years, population, color='red', label='Dane (węzły)')
plt.title('Interpolacja populacji USA')
plt.xlabel('Rok')
plt.ylabel('Populacja')
plt.legend()
plt.grid(True)
plt.show()

x_1990 = (1990 - 1940) / 40

P_1990 = horner(x_1990, coeffs)

true_value_1990 = 248709873

relative_error = abs(P_1990 - true_value_1990) / true_value_1990

print(f"Interpolowana wartość dla roku 1990: {P_1990:.0f}")
print(f"Prawdziwa wartość dla roku 1990: {true_value_1990}")
print(f"Błąd względny: {relative_error:.2%}")


# obliczanie wielomianu Lagrange’a
def lagrange(x, x_nodes, y_nodes):
    n = len(x_nodes)
    result = np.zeros_like(x)
    for i in range(n):
        term = y_nodes[i]
        for j in range(n):
            if i != j:
                term *= (x - x_nodes[j]) / (x_nodes[i] - x_nodes[j])
        result += term
    return result

x_plot = np.linspace(1900, 1990, 91)
y_plot_lagrange = lagrange(x_plot, years, population)


plt.figure(figsize=(10, 6))
plt.plot(x_plot, y_plot_lagrange, label='Wielomian Lagrange’a', color='purple')
plt.scatter(years, population, color='red', label='Dane (węzły)')
plt.title('Interpolacja populacji USA - Wielomian Lagrange’a')
plt.xlabel('Rok')
plt.ylabel('Populacja')
plt.legend()
plt.grid(True)
plt.show()

def newton_polynomial_coeffs(x_nodes, y_nodes):
    n = len(x_nodes)
    dd = np.array(y_nodes, copy=True, dtype=np.double)

    # Obliczanie ilorazów różnicowych
    for i in range(1, n):
        dd[i: n] = (dd[i: n] - dd[i - 1]) / (x_nodes[i: n] - x_nodes[i - 1])

    return dd


def newton_polynomial_values(x_nodes, y_nodes, x):
    a = newton_polynomial_coeffs(x_nodes, y_nodes)
    n = len(x_nodes)
    p = np.ones(shape=(n, len(x)))

    for i in range(1, n):
        for j in range(i):
            p[i] *= (x - x_nodes[j])

    return np.dot(a, p)


xs = np.arange(1900, 1991, 1)
ys = newton_polynomial_values(years, population, xs)

plt.plot(xs, ys, label = 'Wielomian interpolacyjny Newtona')
plt.scatter(years, population, color = 'red', label = 'Węzły interpolacji')
plt.xlabel('Rok')
plt.ylabel('Wartość wielomianu')
plt.title('Wykres wielomianu interpolacyjnego Newtona')
plt.legend()
plt.grid(True)
plt.show()



population_rounded = np.round(population / 1e6) * 1e6


x_rounded = (years - 1940) / 40

#macierz Vandermonde’a dla zaokrąglonych danych
V_rounded = np.vander(x_rounded, increasing=True)

#rozwiązanie układu równań dla współczynników wielomianu
coeffs_rounded = np.linalg.solve(V_rounded, population_rounded)

#obliczenie wartości wielomianu dla roku 1990
P_1990_rounded = horner((1990 - 1940) / 40, coeffs_rounded)

#błąd względny dla zaokrąglonych danych
relative_error_rounded = abs(P_1990_rounded - true_value_1990) / true_value_1990


x_plot = np.linspace(1900, 1990, 91)
y_plot_rounded = horner((x_plot - 1940) / 40, coeffs_rounded)



plt.figure(figsize=(10, 6))
plt.plot(x_plot, y_plot_rounded, label='Wielomian (zaokrąglone dane)', color='orange')
plt.scatter(years, population_rounded, color='red', label='Dane (zaokrąglone)')
plt.title('Interpolacja populacji USA - Zaokrąglone dane')
plt.xlabel('Rok')
plt.ylabel('Populacja')
plt.legend()
plt.grid(True)
plt.show()


print(f"Interpolowana wartość dla roku 1990 (zaokrąglone dane): {P_1990_rounded:.0f}")
print(f"Prawdziwa wartość dla roku 1990: {true_value_1990}")
print(f"Błąd względny (zaokrąglone dane): {relative_error_rounded:.2%}")

print(coeffs)
print(coeffs_rounded)