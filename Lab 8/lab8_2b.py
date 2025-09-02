import numpy as np

phi = [
    lambda x: (x**2 + 2)/3,
    lambda x: np.sqrt(3*x - 2),
    lambda x: 3 - 2/x,
    lambda x: (x**2 - 2)/(2*x - 3)
]

#dokładny pierwiastek
x_start = 2

#początkowe przybliżenie
x0 = 2.5

#liczba iteracji
n = 10

# Dla każdej funkcji phi_i wykonaj iteracje
for i, f in enumerate(phi):
    print(f"\nφ_{i+1}(x):")
    x_vals = [x0] #kolejne przybliżenia
    epsilons = [abs(x0 - x_start)] #błędy względne dla każdej iteracji

    # Iteracje
    for k in range(1, n+1): #w każdej iteracji obliczam nowe przybliżenie
        try:
            x_next = f(x_vals[-1])
        except:
            break

        x_vals.append(x_next)
        epsilons.append(abs(x_next - x_start))

    # Licz rzędy zbieżności
    print("   Przybliżone rzędy zbieżności (od k=2):")
    for k in range(2, len(epsilons) - 1):
        if epsilons[k] != 0 and epsilons[k-1] != 0 and epsilons[k+1] != 0:
            r = np.log(epsilons[k] / epsilons[k+1]) / np.log(epsilons[k-1] / epsilons[k])
            print(f"      r_{k} = {r:.4f}")


# Zoptymalizujemy podejście: zamiast 10000 punktów, zaczniemy od szukania binarnego

def find_min_h(tol=0.001, t_end=0.5, max_iter=50):
    low, high = 1e-6, 0.1
    for _ in range(max_iter):
        h = (low + high) / 2
        n = int(t_end / h)
        y = 1
        for _ in range(n):
            y = y + h * (-5 * y)
        error = abs(y - np.exp(-5 * t_end))
        if error < tol:
            high = h
        else:
            low = h
    final_h = high
    steps = int(t_end / final_h)
    return final_h, steps

print(find_min_h())
