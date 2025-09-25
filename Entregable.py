import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

data = load_breast_cancer()
frame = pd.DataFrame(data.data, columns=data.feature_names)
frame['target'] = data.target

scaler = StandardScaler()
X = scaler.fit_transform(frame.drop('target', axis=1))
y = frame['target']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LogisticRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
acu = accuracy_score(y_test, y_pred)
print(f"\nAccuracy del modelo: {acu}")

plt.figure(figsize=(8,5))
sns.histplot(frame['mean radius'], bins=30, kde=True)
plt.title("Histograma del radio medio")
plt.show()

plt.figure(figsize=(8,5))
sns.scatterplot(x=frame['mean radius'], y=frame['mean texture'], hue=frame['target'], palette='Set1')
plt.title("Dispersión: radio medio vs textura media")
plt.show()


def varianza(x):
    media = sum(x) / len(x)
    return sum((xi - media) ** 2 for xi in x) / len(x)

def desviacion(x):
    return varianza(x) ** 0.5

columna = frame['mean radius'].values
print("\nCálculo de varianza y desviación estándar sobre 'mean radius':")
print(f"Varianza manual: {varianza(columna)}")
print(f"Desviación estándar manual: {desviacion(columna)}")
print(f"Varianza con NumPy: {np.var(columna)}")
print(f"Desviación estándar con NumPy: {np.std(columna)}")
