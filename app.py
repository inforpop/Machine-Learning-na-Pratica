"""
Machine Learning na Prática com Projetos em Python
Dashboard Flask com duas abas: Computação Clássica e Computação Quântica
Autor: Pedro Paulo Ribeiro — www.inforpop.com
"""
import os

from flask import Flask, jsonify, render_template, request

import ml_classico as mc
import ml_quantico as mq

app = Flask(__name__)

CONTATOS = {
    "site": "https://www.inforpop.com",
    "site_texto": "www.inforpop.com",
    "whatsapp": "https://wa.me/5521999618643",
    "whatsapp_texto": "55 21 99961-8643",
    "email": "inforpop@hotmail.com",
    "linkedin": "https://www.linkedin.com/in/pedro-paulo-ribeiro-pcd-1451498/",
    "linkedin_texto": "Pedro Paulo Ribeiro",
}


def _params():
    return request.get_json(silent=True) or {}


def _executa(func, **kw):
    try:
        return jsonify(func(**kw))
    except (ValueError, KeyError) as e:
        return jsonify({"erro": str(e)}), 400


@app.route("/")
def index():
    return render_template(
        "index.html", contatos=CONTATOS,
        datasets={k: v[0] for k, v in mc.DATASETS.items()},
        classificadores={k: v[0] for k, v in mc.CLASSIFICADORES.items()},
        regressores={k: v[0] for k, v in mc.REGRESSORES.items()},
    )


# ------------------------------------------------------------ clássica
@app.post("/api/classico/classificar")
def api_classificar():
    p = _params()
    return _executa(mc.classificar, dataset=p.get("dataset", "iris"),
                    algoritmo=p.get("algoritmo", "floresta"),
                    teste=float(p.get("teste", 0.25)), seed=int(p.get("seed", 42)))


@app.post("/api/classico/comparar")
def api_comparar():
    p = _params()
    return _executa(mc.comparar, dataset=p.get("dataset", "iris"),
                    teste=float(p.get("teste", 0.25)), seed=int(p.get("seed", 42)))


@app.post("/api/classico/regressao")
def api_regressao():
    p = _params()
    return _executa(mc.regredir, algoritmo=p.get("algoritmo", "floresta"),
                    teste=float(p.get("teste", 0.25)), seed=int(p.get("seed", 42)))


@app.post("/api/classico/agrupamento")
def api_agrupamento():
    p = _params()
    return _executa(mc.agrupar, dataset=p.get("dataset", "iris"), k=int(p.get("k", 3)),
                    metodo=p.get("metodo", "kmeans"), seed=int(p.get("seed", 42)))


# ------------------------------------------------------------- quântica
@app.post("/api/quantico/kernel")
def api_kernel():
    p = _params()
    return _executa(mq.kernel_quantico, dataset=p.get("dataset", "iris"),
                    n_qubits=int(p.get("qubits", 3)), reps=int(p.get("reps", 2)),
                    banda=float(p.get("banda", 0.3)),
                    seed=int(p.get("seed", 42)))


@app.post("/api/quantico/vqc")
def api_vqc():
    p = _params()
    return _executa(mq.vqc, dataset=p.get("dataset", "iris"),
                    n_qubits=int(p.get("qubits", 3)), camadas=int(p.get("camadas", 2)),
                    epocas=int(p.get("epocas", 40)), taxa=float(p.get("taxa", 0.1)),
                    seed=int(p.get("seed", 42)))


@app.post("/api/quantico/kmeans")
def api_kmeans_q():
    p = _params()
    return _executa(mq.kmeans_quantico, dataset=p.get("dataset", "iris"),
                    k=int(p.get("k", 3)), n_qubits=int(p.get("qubits", 2)),
                    shots=int(p.get("shots", 1024)), seed=int(p.get("seed", 42)))


@app.get("/saude")
def saude():
    return {"status": "ok"}


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=False)
