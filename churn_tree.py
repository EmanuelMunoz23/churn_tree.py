import logging
import warnings
from pathlib import Path

import joblib
import kagglehub
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from kagglehub import KaggleDatasetAdapter
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    RocCurveDisplay,
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier, plot_tree

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger("churn_tree")

RANDOM_STATE = 42
OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)


# ============================================================
# CARGA DE DATOS
# ============================================================
def cargar_datos() -> pd.DataFrame:
    log.info("Descargando dataset desde Kaggle Hub...")
    df = kagglehub.dataset_load(
        KaggleDatasetAdapter.PANDAS,
        "blastchar/telco-customer-churn",
        "WA_Fn-UseC_-Telco-Customer-Churn.csv",
    )
    log.info("Dataset cargado: %s filas, %s columnas", *df.shape)
    return df


# ============================================================
# PREPROCESAMIENTO (usando Pipeline/ColumnTransformer para robustez)
# ============================================================
def preparar_datos(df: pd.DataFrame):
    df = df.copy()
    df = df.drop(columns=["customerID"], errors="ignore")

    # TotalCharges llega como texto con celdas vacías -> forzar numérico
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

    # Variable objetivo
    df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})
    if df["Churn"].isna().any():
        raise ValueError("Se encontraron valores inesperados en la columna Churn.")

    X = df.drop(columns=["Churn"])
    y = df["Churn"]

    columnas_numericas = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
    columnas_categoricas = X.select_dtypes(include=["object"]).columns.tolist()

    log.info("Variables numéricas (%d): %s", len(columnas_numericas), columnas_numericas)
    log.info("Variables categóricas (%d): %s", len(columnas_categoricas), columnas_categoricas)

    preprocesador = ColumnTransformer(
        transformers=[
            ("num", SimpleImputer(strategy="median"), columnas_numericas),
            (
                "cat",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("onehot", OneHotEncoder(handle_unknown="ignore", drop="if_binary")),
                ]),
                columnas_categoricas,
            ),
        ]
    )

    return X, y, preprocesador


# ============================================================
# ENTRENAMIENTO CON BÚSQUEDA DE HIPERPARÁMETROS
# ============================================================
def entrenar_modelo(X_train, y_train, preprocesador) -> Pipeline:
    pipeline = Pipeline([
        ("preprocesamiento", preprocesador),
        ("modelo", DecisionTreeClassifier(class_weight="balanced", random_state=RANDOM_STATE)),
    ])

    param_grid = {
        "modelo__max_depth": [4, 6, 8, 10, None],
        "modelo__min_samples_leaf": [10, 20, 50],
        "modelo__criterion": ["gini", "entropy"],
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    grid_search = GridSearchCV(
        pipeline,
        param_grid,
        cv=cv,
        scoring="recall",  # priorizamos detectar a los clientes que sí se van
        n_jobs=-1,
        refit=True,
    )

    log.info("Iniciando búsqueda de hiperparámetros (GridSearchCV)...")
    grid_search.fit(X_train, y_train)
    log.info("Mejores hiperparámetros: %s", grid_search.best_params_)
    log.info("Mejor recall en validación cruzada: %.3f", grid_search.best_score_)

    return grid_search.best_estimator_


# ============================================================
# EVALUACIÓN
# ============================================================
def evaluar_modelo(modelo: Pipeline, X_test, y_test) -> dict:
    y_pred = modelo.predict(X_test)
    y_proba = modelo.predict_proba(X_test)[:, 1]

    metricas = {
        "accuracy": accuracy_score(y_test, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_proba),
    }

    log.info("Métricas en test: %s", {k: round(v, 3) for k, v in metricas.items()})
    print("\nMatriz de confusión:\n", confusion_matrix(y_test, y_pred))
    print("\nReporte de clasificación:\n", classification_report(y_test, y_pred))

    RocCurveDisplay.from_predictions(y_test, y_proba)
    plt.title("Curva ROC - Árbol de Decisión (Churn)")
    plt.savefig(OUTPUT_DIR / "roc_curve.png", dpi=150, bbox_inches="tight")
    plt.close()

    return metricas


# ============================================================
# INTERPRETABILIDAD: visualización del árbol e importancia de variables
# ============================================================
def graficar_interpretabilidad(modelo: Pipeline):
    arbol = modelo.named_steps["modelo"]
    preprocesador = modelo.named_steps["preprocesamiento"]
    nombres_features = preprocesador.get_feature_names_out()

    plt.figure(figsize=(22, 10))
    plot_tree(
        arbol,
        feature_names=nombres_features,
        class_names=["No Churn", "Churn"],
        filled=True,
        max_depth=3,
        fontsize=8,
        rounded=True,
    )
    plt.title("Árbol de Decisión - Predicción de Churn (primeros 3 niveles)")
    plt.savefig(OUTPUT_DIR / "arbol_churn.png", dpi=150, bbox_inches="tight")
    plt.close()

    importancias = pd.Series(arbol.feature_importances_, index=nombres_features)
    top10 = importancias.sort_values(ascending=False).head(10)

    plt.figure(figsize=(8, 6))
    top10.plot(kind="barh")
    plt.title("Top 10 variables más importantes para predecir churn")
    plt.xlabel("Importancia (reducción de impureza)")
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "importancia_variables.png", dpi=150, bbox_inches="tight")
    plt.close()

    log.info("Top 10 variables más importantes:\n%s", top10)
    return top10


# ============================================================
# ANÁLISIS DE EQUIDAD (fairness) POR SUBGRUPO
# ============================================================
def analizar_equidad(modelo: Pipeline, X_test: pd.DataFrame, y_test: pd.Series, columna_sensible: str):
    if columna_sensible not in X_test.columns:
        log.warning("Columna sensible '%s' no encontrada; se omite análisis de equidad.", columna_sensible)
        return None

    y_pred = modelo.predict(X_test)
    resultados = X_test.copy()
    resultados["y_real"] = y_test.values
    resultados["y_pred"] = y_pred

    filas = []
    for grupo, subset in resultados.groupby(columna_sensible):
        if subset["y_real"].nunique() < 2:
            continue
        filas.append({
            "grupo": grupo,
            "n": len(subset),
            "recall": recall_score(subset["y_real"], subset["y_pred"]),
            "precision": precision_score(subset["y_real"], subset["y_pred"], zero_division=0),
            "tasa_prediccion_positiva": subset["y_pred"].mean(),
        })

    tabla_equidad = pd.DataFrame(filas)
    log.info("Análisis de equidad por '%s':\n%s", columna_sensible, tabla_equidad)

    if len(tabla_equidad) > 1:
        brecha_recall = tabla_equidad["recall"].max() - tabla_equidad["recall"].min()
        log.info("Brecha máxima de recall entre grupos: %.3f", brecha_recall)

    return tabla_equidad


# ============================================================
# MAIN
# ============================================================
def main():
    df = cargar_datos()
    X, y, preprocesador = preparar_datos(df)

    # División train (80%) / test (20%), con CV estratificado dentro del train
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    modelo = entrenar_modelo(X_train, y_train, preprocesador)

    metricas = evaluar_modelo(modelo, X_test, y_test)
    graficar_interpretabilidad(modelo)

    # Ejemplo de análisis de equidad; ajustar el nombre de columna según el dataset
    analizar_equidad(modelo, X_test, y_test, columna_sensible="gender")

    joblib.dump(modelo, OUTPUT_DIR / "modelo_arbol_churn.joblib")
    log.info("Modelo guardado en %s", OUTPUT_DIR / "modelo_arbol_churn.joblib")

    return modelo, metricas


if __name__ == "__main__":
    main()
