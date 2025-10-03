import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# Dados fictícios: horas de estudo (X) e notas (y)
X = np.array([[1],[2],[3],[4],[5],[6],[7],[8]])
y = np.array([40, 45, 50, 60, 65, 70, 78, 85])

# Criar e treinar o modelo
reg = LinearRegression().fit(X, y)

# Previsões do modelo
y_pred = reg.predict(X)

# Diagnóstico
print("Intercepto (β0):", reg.intercept_)
print("Coeficiente (β1):", reg.coef_[0])
print("R²:", reg.score(X, y))

# Gráfico
plt.scatter(X, y, label="Notas reais", color="blue")
plt.plot(X, y_pred, color="red", label="Reta de regressão")
plt.xlabel("Horas de estudo")
plt.ylabel("Nota da prova")
plt.title("Regressão Linear: Horas de Estudo x Nota")
plt.legend()
plt.show()
