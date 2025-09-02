import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import bisect, newton

def f1(x):
    return x ** 3 - 5 * x

def f2(x):
    return x ** 3 - 3 * x + 1

def f3(x):
    return 2 - x ** 5

def f4(x):
    return x ** 4 - 4.29 * x ** 2 - 5.29

fs = [f1, f2, f3, f4]


# Definicje punktów początkowych
x0_f1 = 1
x0_f2 = 1
x0_f3 = 0.01
x0_f4 = 0.8

x0s = [x0_f1, x0_f2, x0_f3, x0_f4]

def plot_zeroes(zeroes, method):
    x_values = np.linspace(-2.5, 2.5, 400)

    plt.figure(figsize = (12, 8))

    zero_f1 = zeroes[0]
    zero_f2 = zeroes[1]
    zero_f3 = zeroes[2]
    zero_f4 = zeroes[3]

    # Subplot 1
    plt.subplot(2, 2, 1)
    plt.plot(x_values, f1(x_values), label = r'$f_1(x) = x^3 - 5x$')
    plt.scatter([1], [f1(1)], color = 'red', label = r'$x_0 = 1$')
    plt.scatter([0, -np.sqrt(5), np.sqrt(5)], [0, 0, 0], color = 'black', label = 'Zeroes')
    plt.axhline(0, color = 'black', linestyle = '--', linewidth = 0.5)
    plt.scatter(zero_f1, np.zeros(len(zero_f1)), label = 'Calculated zero', color = 'orange')
    plt.title(r'$f_1$')
    plt.legend()

    # Subplot 2
    plt.subplot(2, 2, 2)
    plt.plot(x_values, f2(x_values), label = r'$f_2(x) = x^3 - 3x + 1$')
    plt.scatter([1], [f2(1)], color = 'red', label = r'$x_0 = 1$')
    zeroes_f2 = np.roots([1, 0, -3, 1])
    plt.scatter(zeroes_f2, [0, 0, 0], color = 'black', label = 'Zeroes')
    plt.axhline(0, color = 'black', linestyle = '--', linewidth = 0.5)
    plt.scatter(zero_f2, np.zeros(len(zero_f2)), label = 'Calculated zero', color = 'orange')
    plt.title(r'$f_2$')
    plt.legend()

    # Subplot 3
    plt.subplot(2, 2, 3)
    plt.plot(x_values, f3(x_values), label = r'$f_3(x) = 2 - x^5$')
    plt.scatter([0.01], [f3(0.01)], color = 'red', label = r'$x_0 = 0.01$')
    plt.scatter([2 ** (0.2)], [0], color = 'black', label = 'Zeroes')
    plt.axhline(0, color = 'black', linestyle = '--', linewidth = 0.5)
    plt.scatter(zero_f3,np.zeros(len(zero_f3)), label = 'Calculated zero', color = 'orange')
    plt.title(r'$f_3$')
    plt.legend()

    # Subplot 4
    plt.subplot(2, 2, 4)
    plt.plot(x_values, f4(x_values), label = r'$f_4(x) = x^4 - 4.29x^2 - 5.29$')
    plt.scatter([0.8], [f4(0.8)], color = 'red', label = r'$x_0 = 0.8$')
    plt.scatter([-2.3, 2.3], [0, 0], color = 'black', label = 'Zeroes')
    plt.axhline(0, color = 'black', linestyle = '--', linewidth = 0.5)
    plt.scatter(zero_f4, np.zeros(len(zero_f4)), label = 'Calculated zero', color = 'orange')
    plt.title(r'$f_4$')
    plt.legend()

    plt.suptitle("Calculated zeroes using " + method, fontsize = 16)

    plt.tight_layout()
    plt.show()

def print_zeroes(zeroes):
    for i in range(len(fs)):
            tmp = [str(el) for el in zeroes[i]]
            print("Zero of f", i + 1, ": " , ", ".join(tmp), sep = "")


newton_zeroes = [[newton(fs[i], x0s[i])] for i in range(len(fs))]
plot_zeroes(newton_zeroes, "Newton's method")
print_zeroes(newton_zeroes)

bisect_zeroes = [[bisect(f1, -1, 1)], # dla każdej funkcji dajemy przykładowe przedziały początkowe
                 [bisect(f2, -1, 1)],
                 [bisect(f3, 0, 2)],
                 [bisect(f4, 2, 3)]]

plot_zeroes(bisect_zeroes, "Bisection method")
print_zeroes(bisect_zeroes)
