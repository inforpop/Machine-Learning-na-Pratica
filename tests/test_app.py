"""Testes rápidos: pytest -q"""
import numpy as np
import pytest

from app import app
import ml_quantico as mq


@pytest.fixture
def cliente():
    app.testing = True
    return app.test_client()


def test_pagina(cliente):
    r = cliente.get("/")
    assert r.status_code == 200
    html = r.get_data(as_text=True)
    assert "Computação Clássica" in html and "Computação Quântica" in html
    assert "wa.me/5521999618643" in html


@pytest.mark.parametrize("rota,corpo", [
    ("/api/classico/classificar", {"dataset": "iris", "algoritmo": "svm"}),
    ("/api/classico/comparar", {"dataset": "vinho"}),
    ("/api/classico/regressao", {"algoritmo": "ridge"}),
    ("/api/classico/agrupamento", {"dataset": "iris", "k": 3}),
    ("/api/quantico/kernel", {"dataset": "cancer", "qubits": 3}),
    ("/api/quantico/vqc", {"dataset": "cancer", "qubits": 2, "epocas": 5}),
    ("/api/quantico/kmeans", {"dataset": "iris", "k": 3}),
])
def test_apis(cliente, rota, corpo):
    r = cliente.post(rota, json=corpo)
    assert r.status_code == 200, r.get_data(as_text=True)


def test_estado_bell():
    psi = mq.Circuito(2).h(0).cnot(0, 1).psi[0]
    assert np.allclose(np.abs(psi), [1 / np.sqrt(2), 0, 0, 1 / np.sqrt(2)])


def test_dado_invalido(cliente):
    assert cliente.post("/api/classico/classificar", json={"dataset": "xyz"}).status_code == 400
