import math
import numpy as np
import matplotlib.pyplot as plt

def right_derivative(f, x, h):  # Różnica prawostronna
    return (f(x + h) - f(x)) / h

x = 1
h_values = np.logspace(0, -16, 17)
true_value = 1 + np.tan(x)**2 # Prawdziwa wartość pochodnej

trunc_error = []
round_error = []
comp_error = []

for h in h_values:
    approx_value = right_derivative(np.tan, x, h) # Aproksymowana wartość pochodnej
    error = abs(approx_value - true_value)
    comp_error.append(error) # Błąd obliczeniowy
    round_error.append(2*np.finfo(np.float64).eps / h) # Błąd zaokrągleń
    true_second_derivative = 2 * np.tan(x) * (1 + np.tan(x) ** 2)  #Analityczna druga pochodna tan(x)
    trunc_error.append(true_second_derivative * h / 2) # Błąd obcięcia

plt.figure(figsize=(10, 6))
plt.loglog(h_values, comp_error, label='Computational Error')
plt.loglog(h_values, round_error, label='Rounding Error')
plt.loglog(h_values, trunc_error, label='Truncation Error')
plt.xlabel('h')
plt.ylabel('Error')
plt.title('Error Analysis')
plt.legend()
plt.grid(True, which="both", ls="--")
plt.show()



def central_derivative(f, x, h):
    return (f(x + h) - f(x - h)) / (2 * h)

x = 1
h_values = np.logspace(0, -16, 17)
true_value = 1 + np.tan(x)**2

trunc_error = []
round_error = []
comp_error = []

for h in h_values:
    approx_value = central_derivative(np.tan, x, h) # Aproksymowana wartość pochodnej
    error = abs(approx_value - true_value)
    comp_error.append(error)
    round_error.append(2 * np.finfo(np.float64).eps / h) # Błąd zaokrągleń
    true_third_derivative =2 * true_value + 6*true_value*np.tan(x)**2  # Analityczna trzecia pochodna tan(x)
    trunc_error.append(true_third_derivative * h**2 / 6)  # Błąd obcięcia

plt.figure(figsize=(10, 6))
plt.loglog(h_values, comp_error, label='Computational Error')
plt.loglog(h_values, round_error, label='Rounding Error')
plt.loglog(h_values, trunc_error, label='Truncation Error')
plt.xlabel('h')
plt.ylabel('Error')
plt.title('Error Analysis for Central Difference')
plt.legend()
plt.grid(True, which="both", ls="--")
plt.show()


#Wartości zawarte w sprawozdaniu:

epsilon = np.finfo(np.float64).eps
print(epsilon) #epsilon

M1=2 * np.tan(1) * (1 + np.tan(1) ** 2)
print(M1) #wartość drugiej pochodnej w x=1

hmin1=2*math.sqrt(epsilon/M1)
print(hmin1) #minimalna wartość h

print(np.abs((right_derivative(np.tan, x, hmin1) - true_value) / true_value)) #wartość bezwzględna błędu względnego

M2 = 2 * true_value + 6 * true_value * np.tan(x) ** 2 # Analityczna trzecia pochodna tan(x)
print(M2)

hmin2=math.pow(3*epsilon/M2,1/3)
print(hmin2)

print(np.abs((central_derivative(np.tan, x, hmin2) - true_value) / true_value)) #wartość bezwzględna błędu względnego