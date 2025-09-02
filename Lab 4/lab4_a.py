import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import lagrange, CubicSpline

def f1(x):
    return 1 / (1 + 25 * x**2)

n = 12
x_dense = np.linspace(-1, 1, 1000)

x_uniform = np.linspace(-1, 1, n)
y_uniform = f1(x_uniform)

poly_uniform = lagrange(x_uniform, y_uniform)
y_poly_uniform = poly_uniform(x_dense)

spline = CubicSpline(x_uniform, y_uniform)
y_spline = spline(x_dense)

j = np.arange(1, n + 1)
theta = (2 * j - 1) * np.pi / (2 * n)
x_chebyshev = -np.cos(theta)
y_chebyshev = f1(x_chebyshev)

poly_chebyshev = lagrange(x_chebyshev, y_chebyshev)
y_poly_chebyshev = poly_chebyshev(x_dense)

y_true = f1(x_dense)

plt.figure(figsize=(10, 6))
plt.plot(x_dense, y_true, 'k', label='f1(x) – funkcja Runge\'a')
plt.plot(x_dense, y_poly_uniform, 'r--', label='Lagrange – równoodległe')
plt.plot(x_dense, y_spline, 'g:', label='Spline')
plt.plot(x_uniform, y_uniform, 'ro', markersize=4)
plt.title('Interpolacja funkcji Rungego (równoodległe węzły, n=12)')
plt.xlabel('x')
plt.ylabel('f(x)')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

plt.figure(figsize=(10, 6))
plt.plot(x_dense, y_true, 'k', label='f1(x) – funkcja Runge\'a')
plt.plot(x_dense, y_poly_chebyshev, 'b-.', label='Lagrange – Czebyszew')
plt.plot(x_chebyshev, y_chebyshev, 'bo', markersize=4)
plt.title('Interpolacja funkcji Rungego (węzły Czebyszewa, n=12)')
plt.xlabel('x')
plt.ylabel('f(x)')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()