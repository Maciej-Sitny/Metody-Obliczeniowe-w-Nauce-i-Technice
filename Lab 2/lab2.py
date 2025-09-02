import pandas as pd
import matplotlib.pyplot as plt
import itertools
import numpy as np

import scipy.linalg
# wczytanie danych
column_names = pd.io.parsers.read_csv('../breast-cancer.labels', header=None)
column_names = list(itertools.chain.from_iterable(column_names.values.tolist()))

training_set = pd.io.parsers.read_csv('../breast-cancer-train.dat', header=None, names=column_names)
validate_set = pd.io.parsers.read_csv('../breast-cancer-validate.dat', header=None, names=column_names)

# podział na M i B
train_M = training_set[training_set["Malignant/Benign"] == 'M']
train_B = training_set[training_set["Malignant/Benign"] == 'B']


train_M.hist()
plt.suptitle('Histogram for M')
plt.xlabel('Value')
plt.ylabel('Frequency')
plt.show()

fig, axes = plt.subplots()
hist = train_M['texture (mean)'].hist(ax = axes, legend = True)
plt.suptitle('Histogram for texture value for M', y = 0.93)
fig.text(0.5, 0.03, 'texture value', ha = 'center')
fig.text(0.05, 0.5, 'number of patients', va = 'center', rotation = 'vertical')
plt.show()

train_B.hist()
plt.suptitle('Histogram for B')
plt.xlabel('Value')
plt.ylabel('Frequency')
plt.show()


fig, axes = plt.subplots()
hist = train_B['texture (mean)'].hist(ax = axes, legend = True)
plt.suptitle('Histogram for texture value for B', y = 0.93)
fig.text(0.5, 0.03, 'texture value', ha = 'center')
fig.text(0.05, 0.5, 'number of patients', va = 'center', rotation = 'vertical')
plt.show()


plot = train_B['texture (mean)'].plot(xlabel='patient count', ylabel='texture value', title='Mean texture value', legend=True, style='o')
plot = train_M['texture (mean)'].plot(xlabel='patient count', ylabel='texture value', title='Mean texture value', legend=True, style='o')
plot.legend(['Benign', 'Malignant'])
plt.show()


selected_columns = ['radius (mean)', 'perimeter (mean)', 'area (mean)', 'symmetry (mean)']

# repr liniowa dla zbioru treningowego
X_train_linear = training_set.drop(columns=['Malignant/Benign']).values
y_train = training_set['Malignant/Benign'].values

# repr liniowa dla zbioru walidacyjnego
X_validate_linear = validate_set.drop(columns=['Malignant/Benign']).values
y_validate = validate_set['Malignant/Benign'].values

# repr kwadratowa dla zbioru treningowego
X_train_quadratic = training_set[selected_columns].values
X_train_quadratic = np.hstack([X_train_quadratic, X_train_quadratic**2])

# repr kwadratowa dla zbioru walidacyjnego
X_validate_quadratic = validate_set[selected_columns].values
X_validate_quadratic = np.hstack([X_validate_quadratic, X_validate_quadratic**2])

print("Liniowa reprezentacja dla zbioru treningowego:\n", X_train_linear)
print("Kwadratowa reprezentacja dla zbioru treningowego:\n", X_train_quadratic)
print("Liniowa reprezentacja dla zbioru walidacyjnego:\n", X_validate_linear)
print("Kwadratowa reprezentacja dla zbioru walidacyjnego:\n", X_validate_quadratic)

# wektor b dla zbioru treningowego
b_train = np.where(training_set['Malignant/Benign'] == 'M', 1, -1)

# wektor b dla zbioru walidacyjnego
b_validate = np.where(validate_set['Malignant/Benign'] == 'M', 1, -1)

print("Wektor b dla zbioru treningowego:\n", b_train)
print("Wektor b dla zbioru walidacyjnego:\n", b_validate)

A_linear = X_train_linear.T @ X_train_linear
B_linear = X_train_linear.T @ b_train
weights_linear = np.linalg.solve(A_linear, B_linear)

# wagi dla kwadratowej reprezentacji
A_quadratic = X_train_quadratic.T @ X_train_quadratic
B_quadratic = X_train_quadratic.T @ b_train
weights_quadratic = np.linalg.solve(A_quadratic, B_quadratic)


print("Wagi dla liniowej reprezentacji:\n", weights_linear)
print("Wagi dla kwadratowej reprezentacji:\n", weights_quadratic)



#  wagi dla liniowej reprezentacji używając scipy.linalg.lstsq
weights_linear_lstsq, _, _, _ = scipy.linalg.lstsq(X_train_linear, b_train)

# wagi dla zregularyzowanej reprezentacji liniowej
lambda_reg = 0.01
A_reg = X_train_linear.T @ X_train_linear + lambda_reg * np.eye(X_train_linear.shape[1])
B_reg = X_train_linear.T @ b_train
weights_linear_reg = np.linalg.solve(A_reg, B_reg)


print("Wagi dla liniowej reprezentacji używając scipy.linalg.lstsq:\n", weights_linear_lstsq)
print("Wagi dla zregularyzowanej liniowej reprezentacji (lambda=0.01):\n", weights_linear_reg)

# współczynnik uwarunkowania dla liniowej reprezentacji
cond_linear = np.linalg.cond(A_linear)

# współczynnik uwarunkowania dla kwadratowej reprezentacji
cond_quadratic = np.linalg.cond(A_quadratic)

print("Współczynnik uwarunkowania dla liniowej reprezentacji (A^T A):", cond_linear)
print("Współczynnik uwarunkowania dla kwadratowej reprezentacji (A^T A):", cond_quadratic)

# predykcja liniowa
p_linear = X_validate_linear @ weights_linear

# predykcja kwadratowa
p_quadratic = X_validate_quadratic @ weights_quadratic

def evaluate_predictions(p, b_true):
    pred = np.where(p > 0, 1, -1)

    TP = np.sum((pred == 1) & (b_true == 1))
    TN = np.sum((pred == -1) & (b_true == -1))
    FP = np.sum((pred == 1) & (b_true == -1))
    FN = np.sum((pred == -1) & (b_true == 1))

    acc = (TP + TN) / (TP + TN + FP + FN)
    print(f"Macierz konfuzji:\nTP={TP}, TN={TN}, FP={FP}, FN={FN}")
    print(f"Dokładność: {acc:.2%}")


print("Liniowe")
evaluate_predictions(p_linear, b_validate)


print("Kwadratowe")
evaluate_predictions(p_quadratic, b_validate)