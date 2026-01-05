💼 Aplicación Web Predictora de Salarios

Este proyecto consiste en una aplicación web completa de Machine Learning que predice el salario anual de una persona a partir de información demográfica, educativa y profesional.
La solución integra Scikit-Learn para el entrenamiento del modelo y Flask para el despliegue web, siguiendo buenas prácticas de ciencia de datos y desarrollo de software.

📊 Descripción del Dataset

El conjunto de datos utilizado contiene información real relacionada con salarios y presenta las siguientes variables:

Variables de Entrada

Age – Edad de la persona

Gender – Género (Male / Female)

Education Level – Nivel educativo (Bachelor, Master, PhD)

Job Title – Puesto de trabajo

Years of Experience – Años de experiencia profesional

Variable Objetivo

Salary – Salario anual (numérico)

Las filas con valores faltantes en la variable objetivo (Salary) fueron eliminadas, ya que no es estadísticamente correcto imputar la variable a predecir.

🧠 Enfoque de Machine Learning
Modelo Utilizado

Regresión Lineal (Scikit-Learn)

Se eligió este modelo por su simplicidad, interpretabilidad y adecuación para problemas de regresión con variables continuas.

Preprocesamiento de Datos

Se implementó un Pipeline de Scikit-Learn para garantizar un flujo de datos limpio y reproducible:

Los valores numéricos faltantes se trataron mediante imputación con la mediana

Los valores categóricos faltantes se trataron con el valor más frecuente

Las variables categóricas se codificaron usando One-Hot Encoding

Se utilizó un ColumnTransformer para aplicar correctamente las transformaciones

Entrenamiento del Modelo

División del dataset en 80% entrenamiento y 20% prueba

Entrenamiento del modelo usando un pipeline completo

El modelo entrenado se guardó utilizando joblib

Métricas de Evaluación

El desempeño del modelo se evaluó utilizando:

MAE (Mean Absolute Error)

R² (Coeficiente de determinación)

Estas métricas se muestran en consola al entrenar el modelo.

🌐 Aplicación Web con Flask

Se desarrolló una aplicación web con Flask que permite a los usuarios interactuar con el modelo entrenado.

Funcionalidades

Formulario web para ingresar datos personales y profesionales

Predicción del salario mostrada en la misma página

Interfaz moderna tipo dashboard usando Bootstrap 5

Renderizado condicional del resultado mediante Jinja2

Rutas de la Aplicación

/ → Muestra el formulario principal

/predict → Procesa los datos ingresados y devuelve la predicción en la misma página

🎨 Interfaz de Usuario

La interfaz fue diseñada para ser clara, profesional y fácil de usar:

Diseño responsivo con Bootstrap

Estilo tipo dashboard

Colores profesionales y modernos

Resultado de la predicción destacado visualmente

La predicción se muestra dinámicamente en la misma página utilizando renderizado condicional con Jinja2.

⚙️ Instalación y Ejecución

Sigue estos pasos para ejecutar el proyecto localmente:

# Instalar dependencias
pip install -r requirements.txt

# Entrenar el modelo
python train_model.py

# Ejecutar la aplicación web
python app.py


Luego, abre el navegador en:

http://127.0.0.1:5000
