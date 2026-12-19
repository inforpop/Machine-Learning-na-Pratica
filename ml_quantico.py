"""
Machine Learning na Prática — Computação Quântica
Autor: Pedro Paulo Ribeiro (www.inforpop.com)

Três algoritmos de Machine Learning quântico, executados em um
simulador de vetor de estado escrito em NumPy (leve o bastante para
rodar no Heroku, sem Qiskit):

1. Kernel quântico + SVM   (mapa de atributos ZZ de Havlíček et al., 2019)
2. Classificador Variacional Quântico (VQC) treinado com a regra
   de deslocamento de parâmetros (parameter-shift) + Adam
3. K-Means quântico com distância medida pelo teste SWAP

Tudo é simulação clássica de circuitos quânticos: os resultados são os
mesmos que um computador quântico ideal (sem ruído) produziria; o teste
SWAP inclui ruído de amostragem (número de "shots").
"""
import time

import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, adjusted_rand_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.svm import SVC

from ml_classico import carregar

# Pares de classes usados nas tarefas binárias de cada conjunto
PARES = {"iris": (1, 2), "vinho": (0, 1), "cancer": (0, 1), "digitos": (3, 8)}


# ====================================================== simulador quântico
class Circuito:
    """Simulador de vetor de estado em lote (B estados de n qubits).

    O qubit 0 é o mais significativo. Os ângulos podem ser escalares
    (mesmo valor para o lote) ou vetores com um valor por amostra.
    """

    def __init__(self, n, lote=1):
        self.n, self.B = n, lote
        self.psi = np.zeros((lote, 2 ** n), dtype=complex)
        self.psi[:, 0] = 1.0
        self.portas = []  # para o desenho do circuito

    # ---- aplicação genérica de porta de 1 qubit
    def _u1(self, U, q):
        # Separa as amplitudes com o qubit q em |0⟩ (a0) e em |1⟩ (a1)
        psi = self.psi.reshape(self.B, 2 ** q, 2, 2 ** (self.n - q - 1))
        a0, a1 = psi[:, :, 0, :], psi[:, :, 1, :]
        if U.ndim == 3:  # uma matriz por amostra do lote
            U = U[:, :, :, None, None]
        u00, u01, u10, u11 = U[..., 0, 0, :, :] if U.ndim == 5 else U[0, 0], \
            U[..., 0, 1, :, :] if U.ndim == 5 else U[0, 1], \
            U[..., 1, 0, :, :] if U.ndim == 5 else U[1, 0], \
            U[..., 1, 1, :, :] if U.ndim == 5 else U[1, 1]
        novo = np.empty_like(psi)
        novo[:, :, 0, :] = u00 * a0 + u01 * a1
        novo[:, :, 1, :] = u10 * a0 + u11 * a1
        self.psi = novo.reshape(self.B, -1)

    @staticmethod
    def _lote(theta):
        return np.asarray(theta, dtype=float)

    def h(self, q):
        self._u1(np.array([[1, 1], [1, -1]]) / np.sqrt(2), q)
        self.portas.append(("H", q))
        return self

    def ry(self, theta, q):
        t = self._lote(theta) / 2
        c, s = np.cos(t), np.sin(t)
        U = np.stack([np.stack([c, -s], -1), np.stack([s, c], -1)], -2)
        self._u1(U.astype(complex), q)
        self.portas.append(("RY", q))
        return self

    def rz(self, theta, q):
        t = self._lote(theta) / 2
        z = np.zeros_like(t, dtype=complex)
        U = np.stack([np.stack([np.exp(-1j * t), z], -1),
                      np.stack([z, np.exp(1j * t)], -1)], -2)
        self._u1(U, q)
        self.portas.append(("RZ", q))
        return self

    def cnot(self, c, t):
        psi = self.psi.reshape((self.B,) + (2,) * self.n).copy()
        idx = [slice(None)] * (self.n + 1)
        idx[c + 1] = 1
        eixo = t + 1 if t < c else t  # eixo do alvo dentro da fatia
        psi[tuple(idx)] = np.flip(psi[tuple(idx)], axis=eixo).copy()
        self.psi = psi.reshape(self.B, -1)
        self.portas.append(("CX", c, t))
        return self

    def esperanca_z(self, q=0):
        p = (np.abs(self.psi) ** 2).reshape(self.B, 2 ** q, 2, -1)
        return p[:, :, 0, :].sum((1, 2)) - p[:, :, 1, :].sum((1, 2))

    def desenho(self):
        """Desenho ASCII simplificado do circuito (primeira passada)."""
        linhas = [f"q{q}: ─" for q in range(self.n)]
        for g in self.portas:
            if g[0] == "CX":
                _, c, t = g
                for q in range(self.n):
                    linhas[q] += "─●─" if q == c else "─⊕─" if q == t else \
                        "─│─" if min(c, t) < q < max(c, t) else "───"
            else:
                nome, q0 = g
                for q in range(self.n):
                    linhas[q] += f"[{nome}]".ljust(5, "─") if q == q0 else "─────"
        return "\n".join(l + "─ M" if i == 0 else l + "─" for i, l in enumerate(linhas))


# ================================================================ dados
def _dados_binarios(dataset, n_qubits, seed, max_amostras=160):
    X, y, classes, _ = carregar(dataset)
    a, b = PARES[dataset]
    m = (y == a) | (y == b)
    X, y = X[m], (y[m] == b).astype(int)
    if len(y) > max_amostras:  # mantém a simulação rápida
        X, _, y, _ = train_test_split(X, y, train_size=max_amostras,
                                      random_state=seed, stratify=y)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3,
                                              random_state=seed, stratify=y)
    # Redução para n_qubits atributos (1 atributo por qubit) e escala [0, π]
    pre = StandardScaler().fit(X_tr)
    pca = PCA(n_components=n_qubits, random_state=seed).fit(pre.transform(X_tr))
    esc = MinMaxScaler((0, np.pi)).fit(pca.transform(pre.transform(X_tr)))
    f = lambda Z: np.clip(esc.transform(pca.transform(pre.transform(Z))), 0, np.pi)
    return f(X_tr), f(X_te), y_tr, y_te, [classes[a], classes[b]]


def _resumo(y_te, y_pred, classes):
    return {"acuracia": round(accuracy_score(y_te, y_pred), 4),
            "matriz_confusao": confusion_matrix(y_te, y_pred, labels=[0, 1]).tolist(),
            "classes": classes}


# ================================================== 1. kernel quântico
def mapa_zz(X, reps=2):
    """Mapa de atributos ZZ: H → RZ(2x_i) → emaranhamento ZZ(2(π−x_i)(π−x_j))."""
    n = X.shape[1]
    qc = Circuito(n, len(X))
    for _ in range(reps):
        for q in range(n):
            qc.h(q).rz(2 * X[:, q], q)
        for q in range(n - 1):
            qc.cnot(q, q + 1).rz(2 * (np.pi - X[:, q]) * (np.pi - X[:, q + 1]), q + 1).cnot(q, q + 1)
    return qc


def kernel_quantico(dataset="iris", n_qubits=3, reps=2, banda=0.3, seed=42):
    n_qubits = int(np.clip(n_qubits, 2, 5))
    reps = int(np.clip(reps, 1, 4))
    banda = float(np.clip(banda, 0.05, 1.0))
    X_tr, X_te, y_tr, y_te, classes = _dados_binarios(dataset, n_qubits, seed)
    # Largura de banda: ângulos menores evitam que o kernel vire quase
    # uma matriz identidade (problema conhecido de "concentração do kernel")
    X_tr, X_te = X_tr * banda, X_te * banda

    t0 = time.perf_counter()
    S_tr, S_te = mapa_zz(X_tr, reps).psi, mapa_zz(X_te, reps).psi
    K_tr = np.abs(S_tr.conj() @ S_tr.T) ** 2   # K(x, x') = |⟨φ(x)|φ(x')⟩|²
    K_te = np.abs(S_te.conj() @ S_tr.T) ** 2
    svm_q = SVC(kernel="precomputed", C=1.0).fit(K_tr, y_tr)
    y_q = svm_q.predict(K_te)
    t_q = time.perf_counter() - t0

    t0 = time.perf_counter()
    y_c = SVC(kernel="rbf", gamma="scale").fit(X_tr, y_tr).predict(X_te)
    t_c = time.perf_counter() - t0

    k = min(20, len(K_tr))
    return {
        "modo": "kernel",
        "algoritmo": "SVM com Kernel Quântico (mapa ZZ)",
        "qubits": n_qubits, "repeticoes": reps, "banda": banda,
        "dimensao_hilbert": 2 ** n_qubits,
        "amostras": {"treino": int(len(y_tr)), "teste": int(len(y_te))},
        "quantico": {**_resumo(y_te, y_q, classes), "tempo_ms": round(t_q * 1000, 1),
                     "vetores_suporte": int(svm_q.n_support_.sum())},
        "classico": {**_resumo(y_te, y_c, classes), "tempo_ms": round(t_c * 1000, 1),
                     "nome": "SVM RBF clássico (mesmos atributos)"},
        "kernel_amostra": np.round(K_tr[:k, :k], 3).tolist(),
        "circuito": mapa_zz(X_tr[:1], 1).desenho(),
    }


# ========================================= 2. classificador variacional
def _vqc_z(X, theta, camadas):
    """Codificação RY(x) + ansatz (RY, RZ, cadeia de CNOT) → ⟨Z₀⟩.

    theta pode ter forma (camadas, n, 2) — iguais para todo o lote — ou
    (B, camadas, n, 2), um conjunto de parâmetros por amostra. A segunda
    forma permite calcular todos os deslocamentos do gradiente de uma vez.
    """
    n = X.shape[1]
    T = theta if theta.ndim == 4 else np.broadcast_to(theta, (len(X),) + theta.shape)
    qc = Circuito(n, len(X))
    for q in range(n):
        qc.ry(X[:, q], q)
    for L in range(camadas):
        for q in range(n):
            qc.ry(T[:, L, q, 0], q).rz(T[:, L, q, 1], q)
        for q in range(n - 1):
            qc.cnot(q, q + 1)
        # re-upload dos dados: aumenta a expressividade do modelo
        if L < camadas - 1:
            for q in range(n):
                qc.ry(X[:, q], q)
    return qc.esperanca_z(0), qc


def _prob(z):
    return np.clip((1 - z) / 2, 1e-6, 1 - 1e-6)  # P(classe 1) = P(medir |1⟩)


def vqc(dataset="iris", n_qubits=3, camadas=2, epocas=40, taxa=0.1, seed=42):
    n_qubits = int(np.clip(n_qubits, 2, 4))
    camadas = int(np.clip(camadas, 1, 3))
    epocas = int(np.clip(epocas, 5, 80))
    X_tr, X_te, y_tr, y_te, classes = _dados_binarios(dataset, n_qubits, seed)
    rng = np.random.default_rng(seed)
    theta = rng.uniform(0, 2 * np.pi, (camadas, n_qubits, 2))
    m, v = np.zeros_like(theta), np.zeros_like(theta)
    b1, b2, eps = 0.9, 0.999, 1e-8
    historico = []

    t0 = time.perf_counter()
    for ep in range(1, epocas + 1):
        z, _ = _vqc_z(X_tr, theta, camadas)
        p = _prob(z)
        perda = -np.mean(y_tr * np.log(p) + (1 - y_tr) * np.log(1 - p))
        dL_dp = (p - y_tr) / (p * (1 - p))
        # Regra do deslocamento de parâmetros: ∂⟨Z⟩/∂θ = [f(θ+π/2) − f(θ−π/2)] / 2
        # Todos os 2·P circuitos deslocados são simulados num único lote.
        P, B = theta.size, len(X_tr)
        desloc = np.zeros((2 * P,) + theta.shape)
        desloc[np.arange(P), *np.unravel_index(np.arange(P), theta.shape)] = np.pi / 2
        desloc[P + np.arange(P), *np.unravel_index(np.arange(P), theta.shape)] = -np.pi / 2
        T = np.repeat(theta[None] + desloc, B, axis=0)       # (2P·B, L, n, 2)
        zs = _vqc_z(np.tile(X_tr, (2 * P, 1)), T, camadas)[0].reshape(2 * P, B)
        dz = (zs[:P] - zs[P:]) / 2                             # (P, B)
        grad = (dz * (-0.5) * dL_dp).mean(1).reshape(theta.shape)
        # Otimizador Adam
        m = b1 * m + (1 - b1) * grad
        v = b2 * v + (1 - b2) * grad ** 2
        theta -= taxa * (m / (1 - b1 ** ep)) / (np.sqrt(v / (1 - b2 ** ep)) + eps)
        acc_tr = accuracy_score(y_tr, (p > 0.5).astype(int))
        historico.append({"epoca": ep, "perda": round(float(perda), 4),
                          "acuracia": round(float(acc_tr), 4)})
    t_q = time.perf_counter() - t0

    z_te, qc = _vqc_z(X_te, theta, camadas)
    y_q = (_prob(z_te) > 0.5).astype(int)
    return {
        "modo": "vqc",
        "algoritmo": "Classificador Variacional Quântico (VQC)",
        "qubits": n_qubits, "camadas": camadas, "epocas": epocas,
        "parametros": int(theta.size),
        "amostras": {"treino": int(len(y_tr)), "teste": int(len(y_te))},
        "quantico": {**_resumo(y_te, y_q, classes), "tempo_ms": round(t_q * 1000, 1)},
        "historico": historico,
        "circuito": _vqc_z(X_te[:1], theta, 1)[1].desenho(),
    }


# =========================================== 3. k-means com teste SWAP
def _amplitude(X, n_qubits):
    """Codificação em amplitude: até 2^n − 1 atributos em [0, 1] mais um
    termo constante (preserva a informação de escala) → n qubits."""
    d = 2 ** n_qubits
    k = min(d - 1, X.shape[1])
    Z = np.zeros((len(X), d))
    Z[:, :k] = MinMaxScaler().fit_transform(X[:, :k])
    Z[:, k] = 1.0
    return Z / np.linalg.norm(Z, axis=1, keepdims=True)


def _teste_swap(a, B, shots, rng):
    """P(0) = ½ + ½|⟨a|b⟩|². Estima a fidelidade com 'shots' medições."""
    F = np.clip(np.abs(B @ a) ** 2, 0, 1)
    p0 = 0.5 + 0.5 * F
    if shots:
        p0 = rng.binomial(shots, p0) / shots
    return np.clip(2 * p0 - 1, 0, 1)


def kmeans_quantico(dataset="iris", k=3, n_qubits=2, shots=1024, iteracoes=15, seed=42):
    X, y, classes, _ = carregar(dataset)
    k = int(np.clip(k, 2, 10))
    n_qubits = int(np.clip(n_qubits, 1, 4))
    shots = int(np.clip(shots, 0, 100000))
    rng = np.random.default_rng(seed)
    d = min(2 ** n_qubits - 1, X.shape[1])
    Xs = PCA(n_components=d, random_state=seed).fit_transform(StandardScaler().fit_transform(X))
    E = _amplitude(Xs, n_qubits)

    t0 = time.perf_counter()
    C = E[rng.choice(len(E), k, replace=False)]
    rotulos = np.zeros(len(E), dtype=int)
    for it in range(iteracoes):
        D = np.stack([1 - _teste_swap(c, E, shots, rng) for c in C], 1)  # distância = 1 − F
        novos = D.argmin(1)
        for j in range(k):
            if np.any(novos == j):
                c = E[novos == j].mean(0)
                C[j] = c / np.linalg.norm(c)
        if it and np.array_equal(novos, rotulos):
            break
        rotulos = novos
    t_q = time.perf_counter() - t0
    rot_c = KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(Xs)

    P = PCA(n_components=2).fit_transform(StandardScaler().fit_transform(X))
    return {
        "modo": "kmeans",
        "algoritmo": "K-Means Quântico (distância por teste SWAP)",
        "qubits_por_estado": n_qubits, "qubits_circuito": 2 * n_qubits + 1,
        "shots": shots, "iteracoes": it + 1, "classes": classes,
        "quantico": {"ari": round(float(adjusted_rand_score(y, rotulos)), 4),
                     "tempo_ms": round(t_q * 1000, 1)},
        "classico": {"ari": round(float(adjusted_rand_score(y, rot_c)), 4),
                     "nome": "K-Means clássico (euclidiano)"},
        "pontos": [{"x": round(float(p[0]), 4), "y": round(float(p[1]), 4),
                    "r0": int(a), "r1": int(b)} for p, a, b in zip(P, rotulos, y)],
        "circuito": "\n".join([
            "anc   : ─[H]────●────[H]── M    P(0) = ½ + ½·|⟨a|b⟩|²",
            f"|a⟩ /{n_qubits}: ────────✕──────────    ponto (amplitude)",
            f"|b⟩ /{n_qubits}: ────────✕──────────    centróide",
        ]),
    }
