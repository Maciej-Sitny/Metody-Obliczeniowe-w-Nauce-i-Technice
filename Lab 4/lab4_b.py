import numpy as np
from scipy.interpolate import CubicSpline
from scipy.interpolate import lagrange
import matplotlib.pyplot as plt


# Funkcje
def f1(x):
    return 1 / (1 + 25 * x ** 2)


def f2(x):
    return np.exp(np.cos(x))


# Zakresy dziedziny
domain_f1 = (-1, 1)
domain_f2 = (0, 2 * np.pi)


# Węzły
def wezly_rowne(a, b, n):
    return np.linspace(a, b, n)


def wezly_czebyszewa(a, b, n):
    j = np.arange(1, n + 1)
    x_cheb = np.cos((2 * j - 1) * np.pi / (2 * n))
    return 0.5 * (a + b) + 0.5 * (b - a) * x_cheb  # transformacja do [a, b]


# Oblicz błąd
def oblicz_norme_bledu(f, interpolacja, x_test):
    return np.linalg.norm(f(x_test) - interpolacja(x_test))


# Interpolator Lagrange'a z funkcją jako output
def lagrange_interpolator(x_nodes, y_nodes):
    poly = lagrange(x_nodes, y_nodes)
    return lambda x: poly(x)


# Główna funkcja porównująca
def porownaj_dokladnosc(f, domain, nazwa_funkcji):
    ns = np.arange(4, 51)
    rng = np.random.default_rng(42)
    x_test = rng.uniform(domain[0], domain[1], 500)

    errors_lagrange_rowne = []
    errors_spline = []
    errors_lagrange_czebyszew = []

    for n in ns:
        x_rowne = wezly_rowne(*domain, n)
        x_czeb = wezly_czebyszewa(*domain, n)

        y_rowne = f(x_rowne)
        y_czeb = f(x_czeb)

        # Lagrange - rowne
        interp_lagrange = lagrange_interpolator(x_rowne, y_rowne)
        errors_lagrange_rowne.append(oblicz_norme_bledu(f, interp_lagrange, x_test))

        # Cubic spline
        spline = CubicSpline(x_rowne, y_rowne)
        errors_spline.append(oblicz_norme_bledu(f, spline, x_test))

        # Lagrange - Czebyszew
        interp_czeb = lagrange_interpolator(x_czeb, y_czeb)
        errors_lagrange_czebyszew.append(oblicz_norme_bledu(f, interp_czeb, x_test))

    plt.figure(figsize=(8, 5))
    plt.plot(ns, errors_lagrange_rowne, label="Lagrange (równomierne)")
    plt.plot(ns, errors_spline, label="Cubic Spline")
    plt.plot(ns, errors_lagrange_czebyszew, label="Lagrange (Czebyszew)")
    plt.yscale("log")
    plt.xlabel("Liczba węzłów n")
    plt.ylabel("Norma błędu (log skala)")
    plt.title(f"Porównanie interpolacji dla {nazwa_funkcji}")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()


porownaj_dokladnosc(f1, domain_f1, "f1(x) = 1 / (1 + 25x^2)")
porownaj_dokladnosc(f2, domain_f2, "f2(x) = exp(cos(x))")
