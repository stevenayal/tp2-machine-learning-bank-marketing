# Estructura del Informe Escrito — Trabajo Práctico 2

Este documento define la estructura sugerida para el informe escrito del trabajo práctico. Se espera que el informe final tenga una extensión mínima de **12 páginas**. Cada sección incluye indicaciones sobre qué debe escribirse; el contenido real debe completarse en base a los resultados obtenidos al ejecutar el notebook con el dataset real.

## 1. Carátula

Incluir: nombre de la universidad, carrera, materia, número y nombre del trabajo práctico, nombres e identificación de los integrantes, nombre del docente, y fecha de entrega.

## 2. Resumen

Redactar un resumen breve (150-250 palabras) que sintetice el problema abordado, la metodología utilizada, el modelo principal, las métricas más relevantes obtenidas y la conclusión general. Debe poder leerse de forma independiente al resto del informe.

## 3. Introducción

Explicar qué es el Machine Learning en términos generales, contextualizar el problema de marketing bancario, y justificar por qué la predicción de aceptación de campañas es relevante para una institución financiera.

## 4. Planteamiento del problema

Formular claramente la pregunta de investigación: *¿Es posible predecir, utilizando datos personales, financieros y de contacto, si un cliente aceptará una campaña de depósito bancario?* Explicar el tipo de problema (clasificación supervisada binaria) y su relevancia práctica.

## 5. Objetivos

Detallar el objetivo general del trabajo y los objetivos específicos (exploración, preparación de datos, entrenamiento, evaluación, interpretación, análisis de limitaciones y sesgos), replicando y ampliando lo definido en el notebook.

## 6. Descripción del dataset

Describir el origen del Bank Marketing Dataset, la cantidad de registros y variables, el contexto de recolección (campañas de marketing telefónico) y por qué es adecuado para este problema.

## 7. Variables

Presentar la tabla o diccionario de datos con nombre, tipo, descripción y rol de cada variable (predictora u objetivo), tal como se desarrolla en la sección correspondiente del notebook.

## 8. Exploración inicial

Resumir los principales hallazgos del análisis exploratorio: distribución de la variable objetivo, principales estadísticas descriptivas, relaciones observadas entre variables categóricas/numéricas y la aceptación de la campaña. Incluir las visualizaciones más relevantes generadas en `images/`.

## 9. Preparación de datos

Explicar las decisiones tomadas durante la preparación: transformación de la variable objetivo, tratamiento de valores `unknown`, división en entrenamiento/prueba, y la construcción del pipeline de preprocesamiento (escalado y codificación).

## 10. Metodología

Describir el enfoque metodológico general: por qué se eligió la regresión logística como modelo principal, el rol del árbol de decisión como comparación, y la consideración especial sobre la variable `duration` y la fuga de información.

## 11. Entrenamiento

Detallar la configuración de los modelos entrenados (hiperparámetros utilizados, `random_state=42`, `class_weight="balanced"`), y el proceso de entrenamiento sobre el conjunto de entrenamiento.

## 12. Evaluación

Presentar las métricas obtenidas (accuracy, precision, recall, F1-score, ROC-AUC), la matriz de confusión y la curva ROC. Incluir la tabla comparativa entre la regresión logística y el árbol de decisión. Todos los valores deben provenir de la ejecución real del notebook.

## 13. Interpretación práctica

Explicar en términos de negocio qué significan los resultados obtenidos: qué implican los falsos positivos y falsos negativos en el contexto de una campaña bancaria, y qué utilidad podría tener el modelo para distintas áreas de la institución.

## 14. Limitaciones

Detallar las limitaciones del análisis: carácter histórico del dataset, desbalance de clases, variables no disponibles, posible fuga de información, y la imposibilidad de establecer relaciones causales.

## 15. Sesgos y ética

Analizar los riesgos éticos asociados al uso del modelo: privacidad, consentimiento, posibles sesgos por variables sensibles (edad, trabajo, educación, situación financiera), necesidad de supervisión humana y transparencia en el uso del modelo.

## 16. Conclusiones

Sintetizar los principales hallazgos del trabajo, respondiendo a la pregunta de investigación planteada, indicando la utilidad práctica del modelo y las posibles mejoras futuras.

## 17. Bibliografía

Incluir todas las fuentes citadas a lo largo del informe, siguiendo el formato APA (ver `reports/informe/referencias_apa.md`).

## 18. Nota sobre uso de IA

Incluir la nota estándar sobre el uso de herramientas de inteligencia artificial durante la elaboración del trabajo, aclarando que el análisis, la interpretación y la validación del contenido fueron realizados por los integrantes del grupo.
