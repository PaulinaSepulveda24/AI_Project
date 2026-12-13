# recommendation_system.py
# Sistema de recomendación de libros por temática - Paulina Sepúlveda

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score

# 1. Dataset de catálogo editorial (paginas, valoracion, anio_publicacion)
libros_data = {
    'paginas': [180, 420, 210, 460, 195, 490, 230, 510, 200, 440],
    'valoracion': [4.1, 4.7, 4.2, 4.8, 4.0, 4.9, 4.3, 4.8, 4.1, 4.7],
    'anio': [2015, 2022, 2016, 2023, 2014, 2024, 2017, 2023, 2015, 2021],
    'tematica': [
        'Desarrollo Personal', 'Historia', 'Desarrollo Personal', 'Historia',
        'Desarrollo Personal', 'Historia', 'Desarrollo Personal', 'Historia',
        'Desarrollo Personal', 'Historia'
    ]
}

df_libros = pd.DataFrame(libros_data)

# 2. Definir variables de entrada (X) y categoría objetivo (y)
X = df_libros[['paginas', 'valoracion', 'anio']]
y = df_libros['tematica']

# 3. Dividir los datos en entrenamiento (80%) y prueba (20%)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=15
)

# 4. Crear y entrenar el modelo Naive Bayes Gaussiano
modelo_nb = GaussianNB()
modelo_nb.fit(X_train, y_train)

# 5. Calcular el porcentaje de acierto del modelo
y_pred = modelo_nb.predict(X_test)
score = accuracy_score(y_test, y_pred)
print(f"Rendimiento del modelo: {score * 100:.2f}%")

# 6. Función para recomendar temática según preferencias de lectura
def recomendar_libro(paginas, valoracion, anio):
    nuevo_libro = pd.DataFrame(
        [[paginas, valoracion, anio]],
        columns=['paginas', 'valoracion', 'anio']
    )
    return modelo_nb.predict(nuevo_libro)[0]

# Ejemplo de predicción
recomendacion = recomendar_libro(450, 4.8, 2023)
print(f"Temática recomendada según preferencias: {recomendacion}")