Técnica Seleccionada: Análisis de Componentes Principales (PCA)
DECIDÍ DE MOVER LOS ARCHIVOS A OTRO REPOSITORIO PARA MANTENER UN MAYOR ORDEN EN MI TRABAJO, ESPERO NO LE MOLESTE
Justificación de la Elección: El preprocesamiento (One-Hot Encoding) aumentó la dimensionalidad a 251 features, lo que incrementa el riesgo de overfitting y lentifica el entrenamiento. PCA es la herramienta estándar para reducir features mientras se conserva la mayor parte de la varianza

PARA EJECUTAR SCRIPT: 
1- descargar dependencias del archivo :"requirements.txt"(pip install -r requirements.txt).
2- abrir 
  

RESULTADOS EJECUCION PCA:
- Dimensionalidad Inicial (OHE): 251
- Varianza Objetivo: 0.95
- Componentes Retenidos: 72
- Varianza Explicada Acumulada por las PCs retenidas: 95.17%
- Variables más importantes en PC1: ['num__LIVINGAREA_MEDI', 'num__LIVINGAREA_AVG', 'num__APARTMENTS_MEDI', 'num__APARTMENTS_AVG', 'num__LIVINGAREA_MODE', 'num__TOTALAREA_MODE', 'num__APARTMENTS_MODE', 'num__ELEVATORS_AVG', 'num__ELEVATORS_MEDI', 'num__ELEVATORS_MODE']

Conclusión: El PCA fue exitoso, logrando una reducción del 71% de las variables (de 251 a 72) mientras que las componentes finales retuvieron el 95.17% de la información total. Esto demuestra la alta redundancia existente entre las variables de scoring.
