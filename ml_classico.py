"""
Machine Learning na Prática — Computação Clássica
Autor: Pedro Paulo Ribeiro (www.inforpop.com)

Classificação, regressão e agrupamento com scikit-learn em
conjuntos de dados públicos que já vêm com a biblioteca
(não precisa baixar nada — ideal para o Heroku).
"""
import time

import numpy as np
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.datasets import (load_breast_cancer, load_diabetes, load_digits,
                              load_iris, load_wine)
from sklearn.decomposition import PCA
from sklearn.ensemble import (GradientBoostingClassifier, RandomForestClassifier,
                              RandomForestRegressor)
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import (accuracy_score, adjusted_rand_score, confusion_matrix,
                             f1_score, mean_absolute_error, mean_squared_error,
                             precision_score, r2_score, recall_score,
                             silhouette_score)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

# ---------------------------------------------------------------- dados
DATASETS = {
    "iris": ("Iris (flores, 3 classes)", load_iris),
    "vinho": ("Vinho (3 cultivares)", load_wine),
    "cancer": ("Câncer de mama (2 classes)", load_breast_cancer),
    "digitos": ("Dígitos manuscritos (10 classes)", load_digits),
}

CLASSIFICADORES = {
    "logistica": ("Regressão Logística", lambda s: LogisticRegression(max_iter=2000)),
    "knn": ("K-Vizinhos (KNN)", lambda s: KNeighborsClassifier(n_neighbors=5)),
    "svm": ("SVM (kernel RBF)", lambda s: SVC(kernel="rbf", C=1.0, gamma="scale")),
    "arvore": ("Árvore de Decisão", lambda s: DecisionTreeClassifier(max_depth=5, random_state=s)),
    "floresta": ("Random Forest", lambda s: RandomForestClassifier(n_estimators=150, random_state=s)),
    "boosting": ("Gradient Boosting", lambda s: GradientBoostingClassifier(random_state=s)),
    "bayes": ("Naive Bayes Gaussiano", lambda s: GaussianNB()),
    "mlp": ("Rede Neural (MLP)", lambda s: MLPClassifier(hidden_layer_sizes=(64, 32),
                                                          max_iter=1500, random_state=s)),
}

REGRESSORES = {
    "linear": ("Regressão Linear", lambda s: LinearRegression()),
    "ridge": ("Ridge (L2)", lambda s: Ridge(alpha=1.0)),
    "floresta": ("Random Forest Regressor", lambda s: RandomForestRegressor(n_estimators=200, random_state=s)),
}


def carregar(nome):
    if nome not in DATASETS:
        raise ValueError(f"Conjunto de dados desconhecido: {nome}")
    d = DATASETS[nome][1]()
    return d.data, d.target, list(d.target_names.astype(str)), list(d.feature_names) \
        if hasattr(d, "feature_names") else []


def _modelo(construtor, seed):
    # Padronização + modelo: evita vazamento de dados entre treino e teste
    return make_pipeline(StandardScaler(), construtor(seed))


def _pontos_pca(X_ref, X, *rotulos):
    """Projeta em 2D (PCA) para desenhar o gráfico de dispersão."""
    sc = StandardScaler().fit(X_ref)
    pca = PCA(n_components=2).fit(sc.transform(X_ref))
    P = pca.transform(sc.transform(X))
    return [
        {"x": round(float(p[0]), 4), "y": round(float(p[1]), 4),
         **{f"r{i}": int(r[k]) for i, r in enumerate(rotulos)}}
        for k, p in enumerate(P)
    ], [round(float(v), 4) for v in pca.explained_variance_ratio_]


# ---------------------------------------------------------- classificação
def classificar(dataset="iris", algoritmo="floresta", teste=0.25, seed=42):
    X, y, classes, atributos = carregar(dataset)
    if algoritmo not in CLASSIFICADORES:
        raise ValueError(f"Algoritmo desconhecido: {algoritmo}")
    nome, construtor = CLASSIFICADORES[algoritmo]
    teste = float(np.clip(teste, 0.1, 0.5))

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=teste, random_state=seed, stratify=y)

    t0 = time.perf_counter()
    modelo = _modelo(construtor, seed).fit(X_tr, y_tr)
    t_treino = time.perf_counter() - t0
    y_pred = modelo.predict(X_te)

    cv = cross_val_score(_modelo(construtor, seed), X, y, cv=5)
    pontos, var = _pontos_pca(X_tr, X_te, y_te, y_pred)

    # Importância dos atributos (quando o modelo oferece)
    importancia = []
    est = modelo[-1]
    if hasattr(est, "feature_importances_") and atributos:
        ordem = np.argsort(est.feature_importances_)[::-1][:8]
        importancia = [{"atributo": str(atributos[i]),
                        "valor": round(float(est.feature_importances_[i]), 4)} for i in ordem]

    media = "binary" if len(classes) == 2 else "macro"
    return {
        "modo": "classificacao",
        "dataset": DATASETS[dataset][0],
        "algoritmo": nome,
        "amostras": {"total": int(len(y)), "treino": int(len(y_tr)), "teste": int(len(y_te)),
                     "atributos": int(X.shape[1])},
        "metricas": {
            "acuracia": round(accuracy_score(y_te, y_pred), 4),
            "precisao": round(precision_score(y_te, y_pred, average=media, zero_division=0), 4),
            "recall": round(recall_score(y_te, y_pred, average=media, zero_division=0), 4),
            "f1": round(f1_score(y_te, y_pred, average=media, zero_division=0), 4),
            "cv_media": round(float(cv.mean()), 4),
            "cv_desvio": round(float(cv.std()), 4),
            "tempo_treino_ms": round(t_treino * 1000, 1),
        },
        "classes": classes,
        "matriz_confusao": confusion_matrix(y_te, y_pred).tolist(),
        "pontos": pontos,  # r0 = classe real, r1 = prevista
        "variancia_pca": var,
        "importancia": importancia,
    }


def comparar(dataset="iris", teste=0.25, seed=42):
    """Treina todos os classificadores e devolve um ranking."""
    X, y, _, _ = carregar(dataset)
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=float(np.clip(teste, 0.1, 0.5)), random_state=seed, stratify=y)
    ranking = []
    for chave, (nome, construtor) in CLASSIFICADORES.items():
        t0 = time.perf_counter()
        m = _modelo(construtor, seed).fit(X_tr, y_tr)
        ranking.append({"chave": chave, "algoritmo": nome,
                        "acuracia": round(accuracy_score(y_te, m.predict(X_te)), 4),
                        "tempo_ms": round((time.perf_counter() - t0) * 1000, 1)})
    ranking.sort(key=lambda r: (-r["acuracia"], r["tempo_ms"]))
    return {"modo": "comparacao", "dataset": DATASETS[dataset][0], "ranking": ranking}


# --------------------------------------------------------------- regressão
def regredir(algoritmo="floresta", teste=0.25, seed=42):
    """Diabetes: prever a progressão da doença após 1 ano (valor contínuo)."""
    if algoritmo not in REGRESSORES:
        raise ValueError(f"Regressor desconhecido: {algoritmo}")
    nome, construtor = REGRESSORES[algoritmo]
    d = load_diabetes()
    X_tr, X_te, y_tr, y_te = train_test_split(
        d.data, d.target, test_size=float(np.clip(teste, 0.1, 0.5)), random_state=seed)
    m = _modelo(construtor, seed).fit(X_tr, y_tr)
    y_pred = m.predict(X_te)
    return {
        "modo": "regressao",
        "dataset": "Diabetes (progressão da doença)",
        "algoritmo": nome,
        "metricas": {
            "r2": round(r2_score(y_te, y_pred), 4),
            "rmse": round(float(np.sqrt(mean_squared_error(y_te, y_pred))), 2),
            "mae": round(mean_absolute_error(y_te, y_pred), 2),
        },
        "real_vs_previsto": [{"x": round(float(a), 1), "y": round(float(b), 1)}
                             for a, b in zip(y_te, y_pred)],
    }


# ------------------------------------------------------------- agrupamento
def agrupar(dataset="iris", k=3, metodo="kmeans", seed=42):
    """Aprendizado não supervisionado: o modelo não vê os rótulos."""
    X, y, _, _ = carregar(dataset)
    k = int(np.clip(k, 2, 10))
    Xs = StandardScaler().fit_transform(X)
    if metodo == "hierarquico":
        nome, rotulos = "Agrupamento Hierárquico (Ward)", AgglomerativeClustering(n_clusters=k).fit_predict(Xs)
    else:
        nome, rotulos = "K-Means", KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(Xs)

    # Método do cotovelo (inércia para k = 2..8)
    cotovelo = [{"k": kk, "inercia": round(float(
        KMeans(n_clusters=kk, n_init=10, random_state=seed).fit(Xs).inertia_), 2)}
        for kk in range(2, 9)]
    pontos, var = _pontos_pca(X, X, rotulos, y)
    return {
        "modo": "agrupamento",
        "dataset": DATASETS[dataset][0],
        "algoritmo": nome,
        "metricas": {
            "silhueta": round(float(silhouette_score(Xs, rotulos)), 4),
            "ari": round(float(adjusted_rand_score(y, rotulos)), 4),
            "k": k,
        },
        "pontos": pontos,  # r0 = grupo encontrado, r1 = classe real
        "variancia_pca": var,
        "cotovelo": cotovelo,
    }
