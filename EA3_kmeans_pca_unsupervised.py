"""
-------------------- -------------------- -------------------- -------------------- -------------------- --------------------
hola profe, acá esta la prueba 3:
- Objetivo: realizar un análisis de  los componentes Principales (PCA) del datasete para una reducción dimensional
- uso la opción 3 de los requisitos que usted dio en el documento de información de la nota 3.
SOLO USO EL ENTRENAMIENTO (por el tema del data leakeage).

Requisitos: revisar requirements.txt
-------------------- -------------------- -------------------- -------------------- -------------------- --------------------
"""

import os
import warnings
warnings.filterwarnings('ignore')

import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
import matplotlib.pyplot as plt
import seaborn as sns

sns.set(style='whitegrid')

# -------------------- CONFIGURACIÓN --------------------
#parametros base
TRAIN_PATH = 'data/application_train.csv' 
TARGET_COL = 'TARGET' 
RANDOM_STATE = 42


# Parametros PCA
PCA_VARIANCE = 0.95 # varianza pca
PCA_MAX_COMPONENTS = 80 # Tope en el número de componentes
SAMPLE_PLOT = 3000 # Tamaño de muestra para el gráfico 2D si el dataset es grande

# -------------------- 1 CARGA DE DATOS --------------------
if not os.path.exists(TRAIN_PATH):
    raise FileNotFoundError(f"No se encontró {TRAIN_PATH}. Coloca el CSV del conjunto de entrenamiento en la ruta indicada.")

train = pd.read_csv(TRAIN_PATH)
print('Shape entrenamiento:', train.shape)

# -------------------- 2 SELECCIÓN DE VARIABLES --------------------
# Selecciono todas las numéricas y categóricas, excluyendo  TARGET.
numeric_cols = train.select_dtypes(include=[np.number]).columns.tolist()
numeric_cols = [c for c in numeric_cols if c != TARGET_COL]

cat_cols = train.select_dtypes(include=['object', 'category']).columns.tolist()

print(f'\nVariables numéricas encontradas: {len(numeric_cols)}')
print(f'Variables categóricas encontradas: {len(cat_cols)}')

# OJO: omito el filtrado de variables numéricas por correlación con TARGET, para mantener el carácter puramente NO SUPERVISADO como usted pide.

# -------------------- 3 PREPROCESADOR --------------------
numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler()) # PCA requiere escalado
])

categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='constant', fill_value='MISSING')),
    ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False)) # sparse_output=False para facilitar PCA
])

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_cols),
        ('cat', categorical_transformer, cat_cols)
    ],
    remainder='drop'
)

# -------------------- 4  EJECUCIÓN PCA --------------------
X = train[numeric_cols + cat_cols].copy()
print('\nTransformando y estandarizando datos...')
X_processed = preprocessor.fit_transform(X)
print(f'Dimensión después del preprocesado (one-hot incluido): {X_processed.shape}')

# PCA para conservar la varianza especificada, limitado (por MAX_COMPONENTS)
n_components_pca = PCA_VARIANCE
if PCA_VARIANCE < 1.0:
# si, Usar el valor de varianza objetivo
    pca = PCA(n_components=n_components_pca, random_state=RANDOM_STATE) 
else:
# si no, Usar el valor máximo de componentes
    n_components_pca = min(PCA_MAX_COMPONENTS, X_processed.shape[1])
    pca = PCA(n_components=n_components_pca, random_state=RANDOM_STATE) 

X_pca = pca.fit_transform(X_processed)

# Truncar si,  el número de componentes basado en varianza supera el máximo
if PCA_VARIANCE < 1.0 and X_pca.shape[1] > PCA_MAX_COMPONENTS:
    print(f"PCA con varianza={PCA_VARIANCE} devolvió {X_pca.shape[1]} componentes, truncando a {PCA_MAX_COMPONENTS} para estabilidad.")
    X_pca = X_pca[:, :PCA_MAX_COMPONENTS]



#printear resultados ejecución PCA
print(f'\nComponentes finales retenidos (máx. {PCA_MAX_COMPONENTS}): {X_pca.shape[1]}')
print(f'Varianza explicada acumulada por las primeras 10 PC: {np.cumsum(pca.explained_variance_ratio_)[:10]}')
print('La varianza total explicada por las PC retenidas es:', np.sum(pca.explained_variance_ratio_[:X_pca.shape[1]]))

# -------------------- 5 VISUALIZACIÓN PCA --------------------
def plot_pca_2d(X_pca, title="GRAFICO PCA - PC1 vs PC2"):
    n = X_pca.shape[0]
    if n > SAMPLE_PLOT:
        idx = np.random.RandomState(RANDOM_STATE).choice(n, SAMPLE_PLOT, replace=False)
        Xs = X_pca[idx]
        print(f"Graficando muestra aleatoria de {SAMPLE_PLOT} / {n} observaciones.")
    else:
        Xs = X_pca
        
    plt.figure(figsize=(8,6))
    plt.scatter(Xs[:,0], Xs[:,1], s=8, alpha=0.6)
    plt.title(title)
    plt.xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.2f}%)")
    plt.ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.2f}%)")
    plt.tight_layout()
    plt.show()

plot_pca_2d(X_pca)

# -------------------- 6 CÁLCULO DE LOADINGS--------------------
# Nota: La matriz de loadings es clave para la interpretacion

# Obtener los nombres de las features despues del encoding
feature_names = preprocessor.get_feature_names_out()

# Obtener los pesos (loadings) de la primera componente principal
loadings_pc1 = pd.Series(pca.components_[0], index=feature_names).abs().sort_values(ascending=False).head(10)

print("\nTop 10 Variables más influyentes en PC1 (Importante):")
print(loadings_pc1)

# -------------------- 7 ENTREGABLES PARA README --------------------
## esto lo copio y lo pego en el readme
README_PCA = f"""
PCA Ejecutado (Opción 3 - Tarea No Supervisada):
- Dimensionalidad Inicial (OHE): {X_processed.shape[1]}
- Varianza Objetivo: {PCA_VARIANCE}
- Componentes Retenidos: {X_pca.shape[1]}
- Varianza Explicada Acumulada por las PCs retenidas: {np.sum(pca.explained_variance_ratio_[:X_pca.shape[1]])*100:.2f}%
- Variables más importantes en PC1: {list(loadings_pc1.index)}
"""

print(README_PCA)