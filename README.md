App Análisis Eléctrico

Descripción

Aplicación desarrollada en Python para analizar el comportamiento eléctrico de cargas inductivas, con énfasis en el factor de potencia y la potencia reactiva.

El sistema permite procesar archivos Excel y CSV, realizar análisis estadísticos, aplicar reglas de evaluación eléctrica, detectar anomalías y generar predicciones mediante algoritmos de aprendizaje automático.

Tecnologías utilizadas

Python

Streamlit

Pandas y NumPy

Scikit-learn

XGBoost

Matplotlib y Plotly

SQLite

ReportLab

OpenPyXL

Estructura del proyecto

appy.py: interfaz principal y coordinación de la aplicación.

src/config.py: configuración general.

src/data_io.py: lectura de archivos.

src/processing.py: limpieza y preparación de datos.

src/analysis.py: análisis estadístico y reglas eléctricas.

src/ml_models.py: modelos de aprendizaje automático.

src/charts.py: generación de gráficas.

src/presentation.py: presentación de resultados.

src/reporting.py: generación de reportes e historial.

Instalación

Instalar Python.

Descargar o clonar este repositorio.

Instalar las dependencias:

pip install -r requirements.txt

Ejecutar la aplicación:

streamlit run appy.py
