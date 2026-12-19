// Machine Learning na Prática — Pedro Paulo Ribeiro (www.inforpop.com)
const CORES = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
               "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf"];
const graficos = {};

// ---------------------------------------------------------------- abas
document.querySelectorAll(".aba").forEach(b => b.addEventListener("click", () => {
  document.querySelectorAll(".aba").forEach(x => x.classList.toggle("ativa", x === b));
  document.querySelectorAll(".painel").forEach(p => p.classList.toggle("ativo", p.id === b.dataset.aba));
}));

// rótulos dos controles deslizantes
document.querySelectorAll("input[type=range]").forEach(r => {
  const out = r.parentElement.querySelector("output");
  const upd = () => out.textContent = r.hasAttribute("data-pct") ? Math.round(r.value * 100) + "%" : r.value;
  r.addEventListener("input", upd); upd();
});

// --------------------------------------------------------- formulários
document.querySelectorAll("form.controles").forEach(form => {
  form.addEventListener("submit", e => { e.preventDefault(); executar(form, form.getAttribute("data-rota")); });
  form.querySelectorAll("[data-rota-alt]").forEach(b =>
    b.addEventListener("click", () => executar(form, b.dataset.rotaAlt)));
});

async function executar(form, rota) {
  const saida = document.getElementById(form.getAttribute("data-saida"));  // form.dataset é ocultado pelo campo name="dataset"
  const botoes = form.querySelectorAll("button");
  const dados = Object.fromEntries(new FormData(form).entries());
  botoes.forEach(b => b.disabled = true);
  saida.innerHTML = '<p class="carregando">⏳ Processando…</p>';
  try {
    const resp = await fetch(rota, { method: "POST", headers: { "Content-Type": "application/json" },
                                     body: JSON.stringify(dados) });
    const r = await resp.json();
    if (!resp.ok || r.erro) throw new Error(r.erro || resp.statusText);
    RENDER[r.modo](saida, r);
  } catch (err) {
    saida.innerHTML = `<p class="erro">Erro: ${err.message}</p>`;
  } finally { botoes.forEach(b => b.disabled = false); }
}

// ------------------------------------------------------------ utilidades
const pct = v => (v * 100).toFixed(1) + "%";
const metricas = itens => '<div class="metricas">' + itens.map(([t, v, cls]) =>
  `<div class="metrica ${cls || ""}"><span>${t}</span><b>${v}</b></div>`).join("") + "</div>";

function matriz(m, classes) {
  const max = Math.max(...m.flat());
  let h = '<table class="matriz"><tr><th>Real ↓ / Previsto →</th>' +
          classes.map(c => `<th>${c}</th>`).join("") + "</tr>";
  m.forEach((linha, i) => {
    h += `<tr><th>${classes[i]}</th>` + linha.map((v, j) => {
      const a = max ? v / max : 0;
      const cor = i === j ? `rgba(46,160,67,${0.15 + a * 0.75})` : `rgba(214,39,40,${v ? 0.15 + a * 0.75 : 0.03})`;
      return `<td style="background:${cor};color:${a > .55 ? "#fff" : "#222"}">${v}</td>`;
    }).join("") + "</tr>";
  });
  return h + "</table>";
}

function grafico(id, config) {
  if (graficos[id]) graficos[id].destroy();
  graficos[id] = new Chart(document.getElementById(id), config);
}

function dispersao(id, pontos, chave, nomes, titulo) {
  const grupos = {};
  pontos.forEach(p => (grupos[p[chave]] ??= []).push({ x: p.x, y: p.y }));
  grafico(id, { type: "scatter",
    data: { datasets: Object.keys(grupos).map(g => ({
      label: nomes ? nomes[g] : `Grupo ${+g + 1}`, data: grupos[g],
      backgroundColor: CORES[g % 10] + "cc", pointRadius: 4 })) },
    options: { maintainAspectRatio: false, plugins: { title: { display: !!titulo, text: titulo } },
      scales: { x: { title: { display: true, text: "PC1" } }, y: { title: { display: true, text: "PC2" } } } } });
}

const bloco = (titulo, conteudo) => `<div class="bloco"><h3>${titulo}</h3>${conteudo}</div>`;
const canvas = id => `<div class="grafico"><canvas id="${id}"></canvas></div>`;

// ------------------------------------------------------------ renderizadores
const RENDER = {
  classificacao(el, r) {
    const m = r.metricas;
    el.innerHTML = `<p><b>${r.algoritmo}</b> em <b>${r.dataset}</b> — ${r.amostras.treino} amostras de treino,
      ${r.amostras.teste} de teste, ${r.amostras.atributos} atributos.</p>` +
      metricas([["Acurácia", pct(m.acuracia)], ["Precisão", pct(m.precisao)], ["Recall", pct(m.recall)],
                ["F1", pct(m.f1)], ["Validação cruzada (5)", `${pct(m.cv_media)} ± ${(m.cv_desvio * 100).toFixed(1)}`],
                ["Tempo de treino", m.tempo_treino_ms + " ms"]]) +
      '<div class="grade">' +
      bloco("Matriz de confusão", matriz(r.matriz_confusao, r.classes)) +
      bloco(`Teste projetado por PCA (variância: ${r.variancia_pca.map(pct).join(" + ")}) — cor = classe prevista`, canvas("g-cl-pca")) +
      (r.importancia.length ? bloco("Importância dos atributos", canvas("g-cl-imp")) : "") + "</div>";
    dispersao("g-cl-pca", r.pontos, "r1", r.classes);
    if (r.importancia.length) grafico("g-cl-imp", { type: "bar",
      data: { labels: r.importancia.map(i => i.atributo), datasets: [{ label: "Importância",
        data: r.importancia.map(i => i.valor), backgroundColor: "#13315c" }] },
      options: { indexAxis: "y", maintainAspectRatio: false, plugins: { legend: { display: false } } } });
  },

  comparacao(el, r) {
    el.innerHTML = `<p>Ranking dos ${r.ranking.length} algoritmos em <b>${r.dataset}</b> (mesma divisão treino/teste).
      Vencedor: <b>${r.ranking[0].algoritmo}</b> com ${pct(r.ranking[0].acuracia)}.</p>` + canvas("g-cmp");
    grafico("g-cmp", { type: "bar",
      data: { labels: r.ranking.map(x => x.algoritmo), datasets: [
        { label: "Acurácia (%)", data: r.ranking.map(x => +(x.acuracia * 100).toFixed(2)), backgroundColor: "#13315c", yAxisID: "y" },
        { label: "Tempo (ms)", data: r.ranking.map(x => x.tempo_ms), backgroundColor: "#f2b705", yAxisID: "y1" }] },
      options: { maintainAspectRatio: false, scales: {
        y: { title: { display: true, text: "Acurácia (%)" } },
        y1: { position: "right", grid: { drawOnChartArea: false }, title: { display: true, text: "ms" } } } } });
  },

  regressao(el, r) {
    const m = r.metricas;
    el.innerHTML = `<p><b>${r.algoritmo}</b> em <b>${r.dataset}</b>.</p>` +
      metricas([["R²", m.r2.toFixed(3)], ["RMSE", m.rmse], ["MAE", m.mae]]) + canvas("g-reg");
    const v = r.real_vs_previsto.flatMap(p => [p.x, p.y]);
    const lo = Math.min(...v), hi = Math.max(...v);
    grafico("g-reg", { type: "scatter", data: { datasets: [
      { label: "Amostras de teste", data: r.real_vs_previsto, backgroundColor: "#13315ccc" },
      { label: "Previsão perfeita", type: "line", data: [{ x: lo, y: lo }, { x: hi, y: hi }],
        borderColor: "#d62728", borderDash: [6, 4], pointRadius: 0 }] },
      options: { maintainAspectRatio: false, scales: { x: { title: { display: true, text: "Valor real" } },
        y: { title: { display: true, text: "Valor previsto" } } } } });
  },

  agrupamento(el, r) {
    const m = r.metricas;
    el.innerHTML = `<p><b>${r.algoritmo}</b> em <b>${r.dataset}</b> com k = ${m.k}.</p>` +
      metricas([["Silhueta", m.silhueta.toFixed(3)], ["ARI vs. classes reais", m.ari.toFixed(3)]]) +
      '<div class="grade">' + bloco("Grupos encontrados (PCA)", canvas("g-ag-pca")) +
      bloco("Método do cotovelo (inércia × k)", canvas("g-ag-cot")) + "</div>";
    dispersao("g-ag-pca", r.pontos, "r0");
    grafico("g-ag-cot", { type: "line", data: { labels: r.cotovelo.map(c => c.k),
      datasets: [{ label: "Inércia", data: r.cotovelo.map(c => c.inercia), borderColor: "#13315c", tension: .2 }] },
      options: { maintainAspectRatio: false, scales: { x: { title: { display: true, text: "k" } } } } });
  },

  kernel(el, r) {
    const q = r.quantico, c = r.classico;
    el.innerHTML = `<p>${r.qubits} qubits (espaço de Hilbert com ${r.dimensao_hilbert} dimensões),
      ${r.repeticoes} repetições, largura de banda ${r.banda}. Classes: <b>${q.classes.join(" × ")}</b>.
      ${r.amostras.treino} treino / ${r.amostras.teste} teste.</p>` +
      metricas([["Acurácia — kernel quântico", pct(q.acuracia), "destaque-q"],
                ["Acurácia — SVM RBF clássico", pct(c.acuracia), "destaque-c"],
                ["Vetores de suporte", q.vetores_suporte], ["Tempo quântico (simulado)", q.tempo_ms + " ms"]]) +
      '<div class="grade">' + bloco("Matriz de confusão (quântico)", matriz(q.matriz_confusao, q.classes)) +
      bloco("Amostra da matriz de kernel quântico", canvas("g-kmat")) + "</div>" +
      bloco("Circuito do mapa de atributos ZZ (1 repetição)", `<pre class="circuito">${r.circuito}</pre>`);
    const K = r.kernel_amostra, pts = [];
    K.forEach((l, i) => l.forEach((v, j) => pts.push({ x: j, y: i, v })));
    grafico("g-kmat", { type: "scatter", data: { datasets: [{ label: "K(i,j)", data: pts, pointStyle: "rect",
      pointRadius: 220 / K.length / 2, backgroundColor: pts.map(p => `rgba(91,42,134,${p.v})`) }] },
      options: { maintainAspectRatio: false, plugins: { legend: { display: false },
        tooltip: { callbacks: { label: c => `K(${c.raw.y},${c.raw.x}) = ${c.raw.v}` } } },
        scales: { x: { min: -.5, max: K.length - .5, ticks: { display: false } },
                  y: { min: -.5, max: K.length - .5, reverse: true, ticks: { display: false } } } } });
  },

  vqc(el, r) {
    const q = r.quantico, h = r.historico;
    el.innerHTML = `<p>${r.qubits} qubits, ${r.camadas} camadas, <b>${r.parametros} parâmetros treináveis</b>,
      ${r.epocas} épocas. Classes: <b>${q.classes.join(" × ")}</b>.</p>` +
      metricas([["Acurácia no teste", pct(q.acuracia), "destaque-q"],
                ["Perda final (treino)", h[h.length - 1].perda.toFixed(4)],
                ["Acurácia final (treino)", pct(h[h.length - 1].acuracia)],
                ["Tempo de treino (simulado)", (q.tempo_ms / 1000).toFixed(2) + " s"]]) +
      '<div class="grade">' + bloco("Curva de treinamento", canvas("g-vqc")) +
      bloco("Matriz de confusão (teste)", matriz(q.matriz_confusao, q.classes)) + "</div>" +
      bloco("Circuito: codificação RY(x) + camada variacional", `<pre class="circuito">${r.circuito}</pre>`);
    grafico("g-vqc", { type: "line", data: { labels: h.map(x => x.epoca), datasets: [
      { label: "Perda (entropia cruzada)", data: h.map(x => x.perda), borderColor: "#5b2a86", yAxisID: "y", tension: .2 },
      { label: "Acurácia treino", data: h.map(x => x.acuracia), borderColor: "#f2b705", yAxisID: "y1", tension: .2 }] },
      options: { maintainAspectRatio: false, scales: { x: { title: { display: true, text: "Época" } },
        y1: { position: "right", min: 0, max: 1, grid: { drawOnChartArea: false } } } } });
  },

  kmeans(el, r) {
    el.innerHTML = `<p>Estados de ${r.qubits_por_estado} qubit(s); circuito do teste SWAP com
      ${r.qubits_circuito} qubits; ${r.shots} shots; convergiu em ${r.iteracoes} iterações.</p>` +
      metricas([["ARI — K-Means quântico", r.quantico.ari.toFixed(3), "destaque-q"],
                ["ARI — K-Means clássico", r.classico.ari.toFixed(3), "destaque-c"],
                ["Tempo (simulado)", r.quantico.tempo_ms + " ms"]]) +
      '<div class="grade">' + bloco("Grupos quânticos (PCA)", canvas("g-kq-q")) +
      bloco("Classes reais (PCA)", canvas("g-kq-r")) + "</div>" +
      bloco("Circuito do teste SWAP", `<pre class="circuito">${r.circuito}</pre>`);
    dispersao("g-kq-q", r.pontos, "r0");
    dispersao("g-kq-r", r.pontos, "r1", r.classes);
  },
};
