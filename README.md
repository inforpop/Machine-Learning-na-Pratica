# 🤖 Machine Learning na Prática com Projetos em Python

Dashboard em **Flask** com duas abas — **Computação Clássica** e **Computação Quântica** — pronto para implantação no **Heroku**.

📞 **Meus Contatos:** [www.inforpop.com](https://www.inforpop.com)
📱 WhatsApp: [55 21 99961-8643](https://wa.me/5521999618643)
✉️ Email: inforpop@hotmail.com
🔗 LinkedIn: [Pedro Paulo Ribeiro](https://www.linkedin.com/in/pedro-paulo-ribeiro-pcd-1451498/)

---

## 💻 Aba Computação Clássica (scikit-learn)

| Projeto | O que faz | Métricas e gráficos |
|---|---|---|
| **Classificação** | 8 algoritmos (Regressão Logística, KNN, SVM, Árvore, Random Forest, Gradient Boosting, Naive Bayes, Rede Neural MLP) em 4 conjuntos (Iris, Vinho, Câncer de mama, Dígitos) | Acurácia, precisão, recall, F1, validação cruzada, matriz de confusão, PCA 2D, importância dos atributos |
| **Comparar todos** | Treina os 8 algoritmos na mesma divisão e faz o ranking | Acurácia × tempo de treino |
| **Regressão** | Linear, Ridge e Random Forest no conjunto Diabetes | R², RMSE, MAE, real × previsto |
| **Agrupamento** | K-Means e Hierárquico (Ward) | Silhueta, ARI, PCA 2D, método do cotovelo |

## ⚛️ Aba Computação Quântica (simulador próprio em NumPy)

Um simulador de vetor de estado (portas H, RY, RZ e CNOT, em lote) roda os circuitos sem Qiskit — leve para o Heroku.

| Projeto | O que faz | Comparação |
|---|---|---|
| **SVM com Kernel Quântico** | Mapa de atributos ZZ (Havlíček et al., 2019); K(x,x′) = \|⟨φ(x)\|φ(x′)⟩\|² | SVM RBF clássico |
| **Classificador Variacional (VQC)** | Codificação RY + camadas RY/RZ/CNOT com re-upload dos dados; gradiente pela regra de deslocamento de parâmetros; otimizador Adam | Curva de perda e acurácia |
| **K-Means Quântico** | Codificação em amplitude; distância pelo teste SWAP com ruído de shots | K-Means clássico (ARI) |

> Observação: é uma **simulação clássica** de um computador quântico ideal. Os mesmos circuitos podem ser levados a hardware real (IBM Quantum, Amazon Braket) com Qiskit ou PennyLane.

## ▶️ Rodar localmente

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate   |   Linux/Mac: source .venv/bin/activate
pip install -r requirements.txt
python app.py
# abra http://localhost:5000
```

Testes: `pip install pytest` e depois `pytest -q`

## ☁️ Implantar no Heroku

```bash
heroku login
git init
git add .
git commit -m "Machine Learning na Prática - Clássica e Quântica"
heroku create ml-na-pratica-inforpop      # escolha um nome disponível
git push heroku main                      # ou: git push heroku master
heroku open
```

Arquivos do Heroku já incluídos: `Procfile` (gunicorn), `requirements.txt` e `.python-version` (Python 3.12).

## 📁 Estrutura

```
ml-na-pratica/
├── app.py               # rotas Flask e API JSON
├── ml_classico.py       # classificação, regressão, agrupamento
├── ml_quantico.py       # simulador quântico, kernel quântico, VQC, k-means quântico
├── templates/index.html # dashboard com as duas abas
├── static/css/estilo.css
├── static/js/app.js     # gráficos (Chart.js)
├── static/img/destaque.png
├── tests/test_app.py
├── Procfile  ·  requirements.txt  ·  .python-version
└── README.md
```

## 🔌 API

Todas as rotas recebem JSON via `POST`:

- `/api/classico/classificar` — `dataset`, `algoritmo`, `teste`, `seed`
- `/api/classico/comparar` — `dataset`, `teste`, `seed`
- `/api/classico/regressao` — `algoritmo`, `teste`, `seed`
- `/api/classico/agrupamento` — `dataset`, `k`, `metodo`
- `/api/quantico/kernel` — `dataset`, `qubits`, `reps`, `banda`
- `/api/quantico/vqc` — `dataset`, `qubits`, `camadas`, `epocas`, `taxa`
- `/api/quantico/kmeans` — `dataset`, `k`, `qubits`, `shots`

---
© Pedro Paulo Ribeiro · Qualidade · Agilidade · Simplicidade
