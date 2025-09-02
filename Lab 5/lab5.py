import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

# Dane – populacja USA w latach 1900–1980
years = np.array([1900, 1910, 1920, 1930, 1940, 1950, 1960, 1970, 1980])
population = np.array([
    76212168, 92228496, 106021537, 123202624, 132164569,
    151325798, 179323175, 203302031, 226542199
])

# Przeskalowanie osi x: zamiast lat, liczby od 0 do 80
x = years - 1900
y = population
n = len(x)

# Rzeczywista populacja w 1990 r. (do porównania)
x_pred = 90  # 1990 - 1900
y_true_1990 = 248_709_873

results = []

for m in range(7):
    coeffs = np.polyfit(x, y, m)
    poly = np.poly1d(coeffs)

    # Estymacja na 1990 r.
    y_pred = poly(x_pred)
    rel_error = abs(y_pred - y_true_1990) / y_true_1990

    # Obliczanie AIC i AICc
    y_fit = poly(x)
    residuals = y - y_fit
    rss = np.sum(residuals ** 2)
    mse = rss / n
    k = m + 1

    AIC = 2 * k + n * np.log(mse)
    AICc = AIC + (2 * k * (k + 1)) / (n - k - 1)

    results.append({
        "Stopień m": m,
        "Estymacja 1990": y_pred,
        "Błąd względny [%]": rel_error * 100,
        "AICc": AICc
    })

df = pd.DataFrame(results)
df = df.sort_values("Stopień m")
print(df.to_string(index=False))
