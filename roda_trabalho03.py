# -*- coding: utf-8 -*-
"""Coleta do Relatório 03: lote, concorrência e carga para o pico de 1.600 req/s.

    python prepara_numba.py       # antes, uma vez: retreino Numba + veredito de qualidade
    python roda_trabalho03.py     # coleta completa (~25 min)

Papéis das CPUs (i5-10400F, 6 núcleos físicos, 12 lógicos; o Windows numera os dois
hyperthreads de cada núcleo físico em sequência: 0-1, 2-3, 4-5, ...):

    réplica 0 ............ CPUs lógicas 2,3  (= 1 núcleo físico, como uma vCPU x2 de nuvem)
    réplica 1 ............ CPUs lógicas 4,5
    gerador de carga ..... CPUs lógicas 6-11 (o processo principal, fora das réplicas)

Saídas em artefatos/: resultados.json, ficha_ambiente.txt, curva_lote.csv,
amostras_microbench.csv, amostras_carga.csv.gz (uma linha por pedido medido).
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import os
import statistics
import sys
import threading
import time

for _fluxo in (sys.stdout, sys.stderr):
    try:
        _fluxo.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError):
        pass

import warnings                                                     # noqa: E402
warnings.filterwarnings("ignore")

import numpy as np                                                  # noqa: E402
import psutil                                                       # noqa: E402

from coleta import ficha_ambiente, salvar_amostras                  # noqa: E402
from tartaruga import (CONTRATO, DEMANDA_BLACK_FRIDAY_REQ_S, N_TICKETS,    # noqa: E402
                       N_TREINO, N_VERIFICACAO, PRECO_HORA_USD, SEED,
                       HORAS_MES, carga_aberta, curva_lote, f1_macro,
                       f1_por_classe, gerar_tickets, medir, preprocess_numba,
                       preprocess_rapido, resumo, sessao_onnx, veredito_qualidade)
from servidor import Servidor                                       # noqa: E402

ARTEFATOS = "artefatos"
MODELOS = os.path.join(ARTEFATOS, "modelos")
SLO_MS = CONTRATO["p95_ms"]
PICO = DEMANDA_BLACK_FRIDAY_REQ_S                     # 1.600 req/s
REPLICA_0, REPLICA_1 = [2, 3], [4, 5]
CPUS_GERADOR = list(range(6, 12))
REPLICA_FISICA = [2, 4]                               # 2 núcleos físicos (premissa alternativa)
LOTES = (1, 2, 4, 8, 16, 32, 64, 128, 256)
LIMIAR_JOELHO = 0.25
ORCAMENTO_PP = 1.0

VARIANTES = {
    "A": {"nome": "T02: preprocess_rapido + destilado h1024 int8 (ORT)",
          "modelo": os.path.join(MODELOS, "destilado_h1024_int8.onnx"),
          "pre": "preprocess_rapido", "fn_pre": preprocess_rapido,
          "predicoes": os.path.join(ARTEFATOS, "predicoes_t02_destilado_h1024_onnx_int8.csv")},
    "B": {"nome": "Numba: preprocess_numba + aluno h1024 (12 épocas) int8 (ORT)",
          "modelo": os.path.join(MODELOS, "aluno_numba_h1024_e12_int8.onnx"),
          "pre": "preprocess_numba", "fn_pre": preprocess_numba,
          "predicoes": os.path.join(ARTEFATOS, "predicoes_aluno_numba_h1024_e12_int8.csv")},
    "P": {"nome": "Numba: preprocess_numba + professor retreinado int8 (ORT) [tentativa]",
          "modelo": os.path.join(MODELOS, "professor_numba_int8.onnx"),
          "pre": "preprocess_numba", "fn_pre": preprocess_numba,
          "predicoes": os.path.join(ARTEFATOS, "predicoes_professor_numba_int8.csv")},
}

RES: dict = {}


def titulo(t):
    print("\n" + "=" * 78 + "\n" + t + "\n" + "=" * 78, flush=True)


def salvar_res():
    with open(os.path.join(ARTEFATOS, "resultados.json"), "w", encoding="utf-8") as f:
        json.dump(RES, f, indent=2, ensure_ascii=False, default=str)


def fixar(cpus):
    psutil.Process().cpu_affinity(list(cpus))


# --------------------------------------------------------------------- dados
TEXTOS, _ROT = gerar_tickets(N_TICKETS, SEED)
TEXTOS_TESTE = TEXTOS[N_TREINO:]


def custo_mensal(replicas):
    return replicas * PRECO_HORA_USD * HORAS_MES


# --------------------------------------------------------------------- 1. ficha
def secao_ficha(args):
    titulo("FICHA DE AMBIENTE")
    ficha = ficha_ambiente(mostrar=True, extras={
        "l3_manual": "12 MB (Win32_Processor.L3CacheSize; a sonda não lê L3 no Windows)",
        "topologia": "12 lógicas = 6 núcleos x 2 hyperthreads; pares (0,1) (2,3) (4,5) ...",
        "replica_0_cpus": REPLICA_0, "replica_1_cpus": REPLICA_1,
        "gerador_cpus": CPUS_GERADOR, "replica_fisica_cpus": REPLICA_FISICA,
        "energia": "desktop na tomada (sem bateria)",
        "duracao_carga_s": args.duracao, "aquecimento_carga_s": args.aquec,
    })
    with open(os.path.join(ARTEFATOS, "ficha_ambiente.txt"), "w", encoding="utf-8") as f:
        for k, v in ficha.items():
            f.write(f"{k:<24} {v}\n")
    RES["ficha_ambiente"] = {k: str(v) for k, v in ficha.items()}


# --------------------------------------------------------------------- 2. ponto de partida
def servir_local(var, sessao):
    pre = var["fn_pre"]
    return lambda texto: int(sessao.run(None, {"entrada": pre(texto)[None, :]})[0].argmax())


def secao_ponto_partida(args):
    """Serial, um chamado por vez, réplica 0 (CPUs 2,3), ORT 2 threads: o protocolo do T02."""
    titulo("PONTO DE PARTIDA: serial, 1 chamado por vez, CPUs 2,3, ORT 2 threads")
    fixar(REPLICA_0)
    for t in TEXTOS[:N_TREINO]:                         # aquece memo do md5 e JIT do Numba
        preprocess_rapido(t)
        preprocess_numba(t)
    sess = {k: sessao_onnx(v["modelo"], threads=2) for k, v in VARIANTES.items()}
    fns = {f"fim_a_fim_{k}": servir_local(VARIANTES[k], sess[k]) for k in VARIANTES}
    fns.update({f"pre_{k}": VARIANTES[k]["fn_pre"] for k in VARIANTES})
    # intercalado: 5 rodadas de 20 por função, a ordem gira, mesmos chamados
    rodadas, n_rod, aq = 5, args.n // 5, 5
    am = {k: [] for k in fns}
    nomes = list(fns)
    for r in range(rodadas):
        ordem = nomes[r % len(nomes):] + nomes[:r % len(nomes)]
        ini = (r * (n_rod + aq)) % len(TEXTOS_TESTE)
        fatia = TEXTOS_TESTE[ini:ini + n_rod + aq]
        for nome in ordem:
            am[nome] += medir(fns[nome], n=n_rod, aquecimento=aq, entradas=fatia)
    # pré-processamento com mais amostras (entra no p95 fim a fim do ponto de operação)
    for k in VARIANTES:
        am[f"pre_{k}_n800"] = medir(VARIANTES[k]["fn_pre"], n=800, aquecimento=50,
                                    entradas=TEXTOS_TESTE)
    r = {k: resumo(k, v) for k, v in am.items()}
    for k in VARIANTES:
        r[f"fim_a_fim_{k}"]["req_s"] = 1000 / r[f"fim_a_fim_{k}"]["p50"]
    RES["ponto_partida"] = {"medido": r, "protocolo": {
        "rodadas": rodadas, "n_por_rodada": n_rod, "aquecimento_por_rodada": aq,
        "cpus": REPLICA_0, "threads_ort": 2, "entradas": "b.textos_teste (variados)"}}
    salvar_amostras(os.path.join(ARTEFATOS, "amostras_microbench.csv"),
                    {"ponto_partida/" + k: v for k, v in am.items()})
    del sess
    salvar_res()
    return am


# --------------------------------------------------------------------- 3. lote
def joelho(curva, limiar=LIMIAR_JOELHO):
    """Primeiro lote em que DOBRAR o lote rende menos de `limiar` a mais de req/s."""
    anterior = None
    for linha in curva:
        if anterior is not None and linha["req_s"] / anterior - 1 < limiar:
            return linha["lote"]
        anterior = linha["req_s"]
    return None


def simular_lote_dinamico(chegada_req_s, n_max, t_max_ms, custo_ms, n_req=20000, seed=SEED):
    """Fila com lote dinâmico (Aula 5, 3.1), um trabalhador: fecha com N itens ou T ms
    depois do 1º, o que vier primeiro, e nunca antes de o trabalhador ficar livre."""
    rng = np.random.default_rng(seed)
    chegada = np.cumsum(rng.exponential(1000.0 / chegada_req_s, n_req))
    livre, i = 0.0, 0
    lat, tamanhos, ocupado = [], [], 0.0
    while i < n_req:
        j_cheio = i + n_max - 1
        t_cheio = chegada[j_cheio] if j_cheio < n_req else float("inf")
        fecha = max(min(chegada[i] + t_max_ms, t_cheio), livre)
        j = i
        while j < n_req and chegada[j] <= fecha and j - i < n_max:
            j += 1
        k = j - i
        c = custo_ms(k)
        fim = fecha + c
        lat.extend(fim - chegada[i:j])
        tamanhos.append(k)
        ocupado += c
        livre, i = fim, j
    lat = np.array(lat[n_req // 10:])                  # descarta o começo (fila vazia)
    return {"p50": float(np.percentile(lat, 50)), "p95": float(np.percentile(lat, 95)),
            "p99": float(np.percentile(lat, 99)), "lote_medio": float(np.mean(tamanhos)),
            "utilizacao": ocupado / chegada[-1]}


def secao_lote(args, am_partida):
    titulo("LOTE: curva latência x lote do modelo (curva_lote, n=100, CPUs 2,3, ORT 2 threads)")
    fixar(REPLICA_0)
    res = {}
    linhas_csv = []
    for k, var in VARIANTES.items():
        sess = sessao_onnx(var["modelo"], threads=2)
        x = var["fn_pre"](TEXTOS_TESTE[0])[None, :]
        print(f"\n[{k}] {var['nome']}")
        curva = curva_lote(lambda xb: sess.run(None, {"entrada": xb}), x, lotes=LOTES, n=100,
                           aquecimento=10)
        pre = resumo(f"pre {k} (n=800)", am_partida[f"pre_{k}_n800"])
        lam_rep = PICO / 2                               # 2 réplicas -> 800 req/s cada
        tabela = []
        for l in curva:
            espera = (l["lote"] - 1) / lam_rep * 1000
            p95_fim = espera + pre["p95"] + l["p95_ms"]
            p95_fim_depois = espera + l["lote"] * pre["p95"] + l["p95_ms"]
            tabela.append({**l, "espera_ms": espera, "p95_fim_a_fim_ms": p95_fim,
                           "p95_fim_a_fim_pre_depois_ms": p95_fim_depois,
                           "cabe": p95_fim <= SLO_MS})
            linhas_csv.append({"variante": k, **tabela[-1]})
        j = joelho(curva)
        cabem = [t["lote"] for t in tabela if t["cabe"]]
        op = max(cabem) if cabem else None
        # Lote dinâmico com T = 0: não há espera de formação; o pior caso é servir um lote
        # CHEIO (N pré-processamentos em série + modelo no lote N). N = maior lote em que
        # isso ainda cabe no SLO.
        n_dyn = max([t["lote"] for t in tabela
                     if t["lote"] * pre["p95"] + t["p95_ms"] <= SLO_MS] or [1])
        print(f"  N do lote dinâmico com T=0 (N x pre_p95 + modelo_p95(N) <= {SLO_MS}): {n_dyn}")
        print(f"  joelho (dobrar o lote rende < {LIMIAR_JOELHO:.0%} de req/s): lote {j}")
        print(f"  ponto de operação a {lam_rep:.0f} req/s por réplica: lote {op}")
        print(f"  {'lote':>5} {'espera':>8} {'pre p95':>8} {'mod p95':>8} {'p95 fim':>8}  cabe?")
        for t in tabela:
            print(f"  {t['lote']:>5} {t['espera_ms']:>8.2f} {pre['p95']:>8.2f} "
                  f"{t['p95_ms']:>8.2f} {t['p95_fim_a_fim_ms']:>8.2f}  {t['cabe']}")

        # simulação do lote dinâmico (custo de um lote = k pré-processamentos + modelo)
        lotes_arr = np.array([l["lote"] for l in curva], dtype=float)
        p50_arr = np.array([l["p50_ms"] for l in curva])

        def custo(kk, _pre=pre["p50"]):
            return kk * _pre + float(np.interp(kk, lotes_arr, p50_arr))

        sims = []
        for lam in (PICO / 2, PICO):
            for n_max in (1, 2, 4, 8, 16):
                for t_max in (0.0, 0.5, 1.0, 2.0):
                    if n_max == 1 and t_max > 0:
                        continue
                    s = simular_lote_dinamico(lam, n_max, t_max, custo)
                    sims.append({"chegada": lam, "N": n_max, "T_ms": t_max, **s,
                                 "cabe": s["p95"] <= SLO_MS})
        print(f"\n  simulação (1 trabalhador, chegadas Poisson), custo(k) = k x pre_p50 + modelo_p50(k)")
        print(f"  {'chegada':>7} {'N':>3} {'T':>4} | {'lote':>5} {'p50':>6} {'p95':>6} {'util':>5}")
        for s in sims:
            print(f"  {s['chegada']:>7.0f} {s['N']:>3} {s['T_ms']:>4.1f} | {s['lote_medio']:>5.2f} "
                  f"{s['p50']:>6.2f} {s['p95']:>6.2f} {s['utilizacao']:>5.0%}"
                  f"{'' if s['cabe'] else '  VIOLA'}")
        res[k] = {"curva": tabela, "joelho": j, "joelhos_limiar": {
                      str(li): joelho(curva, li) for li in (0.10, 0.25, 0.50)},
                  "ponto_operacao": op, "n_dinamico_t0": n_dyn,
                  "lambda_replica": lam_rep, "pre": pre,
                  "simulacao": sims}
        del sess
    with open(os.path.join(ARTEFATOS, "curva_lote.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(linhas_csv[0]))
        w.writeheader()
        w.writerows(linhas_csv)
    RES["lote"] = res
    salvar_res()
    return res


# --------------------------------------------------------------------- 4. qualidade
def ler_predicoes(caminho):
    with open(caminho, encoding="utf-8") as f:
        linhas = list(csv.DictReader(f))
    return (np.array([int(l["y"]) for l in linhas]),
            np.array([int(l["pred_referencia"]) for l in linhas]),
            np.array([int(l["pred_variante"]) for l in linhas]))


def secao_qualidade(lotes_escolhidos):
    titulo("QUALIDADE: lote 1 x lote escolhido, e veredito contra o orçamento")
    textos, rot = gerar_tickets(N_VERIFICACAO, SEED + 1)
    res = {}
    for k, var in VARIANTES.items():
        y, pred_ref, _ = ler_predicoes(var["predicoes"])
        assert np.array_equal(y, np.array(rot))
        X = np.stack([var["fn_pre"](t) for t in textos]).astype(np.float32)
        sess = sessao_onnx(var["modelo"], threads=2)

        def prever_em_lotes(lote):
            return np.concatenate([sess.run(None, {"entrada": X[i:i + lote]})[0].argmax(1)
                                   for i in range(0, len(X), lote)])

        p1 = prever_em_lotes(1)
        res[k] = {"lote_1": {"f1": f1_macro(y, p1)}}
        print(f"\n[{k}] {var['nome']}: macro-F1 em lote 1 = {f1_macro(y, p1):.4f}")
        for lote in sorted({2, 4, 8, lotes_escolhidos.get(k, 1), 256}):
            if lote == 1:
                continue
            pl = prever_em_lotes(lote)
            alt = int(np.sum(pl != p1))
            vq = veredito_qualidade(y, pred_ref, pl, ORCAMENTO_PP, nome=f"{k} lote {lote}",
                                    imprimir=False)
            res[k][f"lote_{lote}"] = {"alteradas_vs_lote1": alt, "f1": f1_macro(y, pl),
                                      "f1_por_classe": f1_por_classe(y, pl).tolist(), **vq}
            print(f"  lote {lote:>3}: {alt} predições diferentes do lote 1 · F1 {f1_macro(y, pl):.4f} "
                  f"· queda {vq['queda_pp']:+.2f} p.p. IC [{vq['ic_inf_pp']:+.2f}, "
                  f"{vq['ic_sup_pp']:+.2f}] -> {vq['conclusao']}")
        vq1 = veredito_qualidade(y, pred_ref, p1, ORCAMENTO_PP, nome=f"{k} lote 1")
        res[k]["lote_1"].update({"f1_por_classe": f1_por_classe(y, p1).tolist(), **vq1})
        del sess
    RES["qualidade"] = res
    salvar_res()


# --------------------------------------------------------------------- 5. carga
class Gravador:
    """Acumula as latências brutas de todas as rodadas de carga (CSV comprimido)."""

    def __init__(self, caminho):
        self.f = gzip.open(caminho, "wt", newline="", encoding="utf-8")
        self.w = csv.writer(self.f)
        self.w.writerow(["config", "taxa_req_s", "repeticao", "i", "latencia_ms", "servico_ms"])

    def gravar(self, config, taxa, rep, r):
        self.w.writerows((config, taxa, rep, i, f"{a:.4f}", f"{s:.4f}")
                         for i, (a, s) in enumerate(zip(r["latencias_ms"], r["servico_ms"])))

    def fechar(self):
        self.f.close()


def rodar_taxa(srv, taxa, args, fn=None, entradas=None):
    lotes0, oc0 = srv.estatisticas()
    t0 = time.perf_counter()
    r = carga_aberta(fn or srv.chamar, taxa, duracao_s=args.duracao, aquecimento_s=args.aquec,
                     trabalhadores=64, entradas=entradas if entradas is not None else TEXTOS_TESTE)
    parede = time.perf_counter() - t0
    lotes1, oc1 = srv.estatisticas()
    novos = lotes1[len(lotes0):]
    n_trab = len(oc1) * srv.config["threads_trab"]
    lat = r["latencias_ms"]
    out = {"taxa_req_s": taxa, "n": r["n"], "p50": statistics.median(lat),
           "p95": float(np.percentile(lat, 95)), "p99": float(np.percentile(lat, 99)),
           "cv": statistics.pstdev(lat) / statistics.mean(lat) * 100,
           "vazao_req_s": r["vazao_req_s"], "atraso_gerador_p99_ms": r["atraso_gerador_p99_ms"],
           "servico_p50": statistics.median(r["servico_ms"]),
           "lote_medio": float(np.mean(novos)) if novos else None,
           "lote_max": int(max(novos)) if novos else None,
           "utilizacao": (sum(oc1) - sum(oc0)) / (parede * n_trab),
           "cumpre_slo": float(np.percentile(lat, 95)) <= SLO_MS}
    return out, r


def varrer(srv, nome, taxas, args, grav, rep=0):
    linhas = []
    for taxa in taxas:
        out, r = rodar_taxa(srv, taxa, args)
        grav.gravar(nome, taxa, rep, r)
        linhas.append(out)
        print(f"    lote médio {out['lote_medio'] or 0:.2f} · utilização {out['utilizacao']:.0%}",
              flush=True)
        saturou = out["vazao_req_s"] < 0.9 * taxa or out["p95"] > 50
        if saturou:
            print("    -> saturou; para a varredura desta configuração", flush=True)
            break
    return linhas


def memoria_trabalhadores(srv):
    return [psutil.Process(pid).memory_info().rss / 1e6 for pid in srv.pids]


def capacidade(linhas):
    """Maior taxa ofertada com p95 <= SLO e vazão >= 95% da taxa; e a vazão máxima atendida."""
    ok = [l["taxa_req_s"] for l in linhas if l["p95"] <= SLO_MS and l["vazao_req_s"] >= 0.95 * l["taxa_req_s"]]
    return {"cap_slo_req_s": max(ok) if ok else 0,
            "vazao_max_req_s": max(l["vazao_req_s"] for l in linhas)}


def carga_fechada(fn, clientes, duracao_s, entradas, aquecimento_s=1.0):
    """Gerador FECHADO: cada cliente manda o próximo só quando o anterior volta."""
    fim_aquec = time.perf_counter() + aquecimento_s
    fim = fim_aquec + duracao_s
    lat = [[] for _ in range(clientes)]

    def cliente(c):
        k = c
        while True:
            t = time.perf_counter()
            if t >= fim:
                return
            fn(entradas[k % len(entradas)])
            if t >= fim_aquec:
                lat[c].append((time.perf_counter() - t) * 1000)
            k += clientes

    ths = [threading.Thread(target=cliente, args=(c,)) for c in range(clientes)]
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    todas = [v for l in lat for v in l]
    return {"clientes": clientes, "n": len(todas), "p50": statistics.median(todas),
            "p95": float(np.percentile(todas, 95)), "p99": float(np.percentile(todas, 99)),
            "vazao_req_s": len(todas) / duracao_s}


def secao_carga(args, n_op):
    titulo("CARGA: gerador aberto (carga_aberta), servidor em processos separados")
    fixar(CPUS_GERADOR)
    grav = Gravador(os.path.join(ARTEFATOS, "amostras_carga.csv.gz"))
    taxas = (200, 400, 600, 800, 1000, 1200, 1400, 1600, 2000, 2400, 2800, 3200, 4000)
    A, B, P = VARIANTES["A"], VARIANTES["B"], VARIANTES["P"]
    nA, nB, nP = n_op["A_experimento"], n_op["B"], n_op["P"]
    configs = [
        # nome, variante, réplicas, procs, threads_trab, threads_ort, N, T
        ("eco (só gerador + IPC)", None, [REPLICA_0], 1, 1, 1, 1, 0.0),
        ("A serial (1 proc, ORT 2 thr)", A, [REPLICA_0], 1, 1, 2, 1, 0.0),
        (f"A lote N={nA}", A, [REPLICA_0], 1, 1, 2, nA, 0.0),
        ("A 2 threads (1 proc)", A, [REPLICA_0], 1, 2, 1, 1, 0.0),
        ("A 2 processos", A, [REPLICA_0], 2, 1, 1, 1, 0.0),
        ("A 2 processos (2 núcleos físicos)", A, [REPLICA_FISICA], 2, 1, 1, 1, 0.0),
        ("B serial (1 proc, ORT 2 thr)", B, [REPLICA_0], 1, 1, 2, 1, 0.0),
        (f"B lote N={nB}", B, [REPLICA_0], 1, 1, 2, nB, 0.0),
        (f"B lote N={nB}, 2 threads (1 proc)", B, [REPLICA_0], 1, 2, 1, nB, 0.0),
        (f"B lote N={nB}, 2 processos", B, [REPLICA_0], 2, 1, 1, nB, 0.0),
        (f"P lote N={nP} [tentativa: professor int8]", P, [REPLICA_0], 1, 1, 2, nP, 0.0),
    ]
    if args.so_final:
        configs = []
    res = {}
    candidatos = []
    for nome, var, reps, procs, thr, thr_ort, n_max, t_max in configs:
        print(f"\n## {nome}", flush=True)
        with Servidor(var["modelo"] if var else None, var["pre"] if var else "eco", reps,
                      procs_por_replica=procs, threads_trab=thr, threads_ort=thr_ort,
                      n_max=n_max, t_max_ms=t_max) as srv:
            mem = memoria_trabalhadores(srv)
            linhas = varrer(srv, nome, taxas, args, grav)
            res[nome] = {"config": srv.config, "memoria_trab_mb": mem, "linhas": linhas,
                         **capacidade(linhas)}
        if var is B and n_max > 1:
            candidatos.append((res[nome]["cap_slo_req_s"], -procs, -thr,
                               {"de": nome, "procs": procs, "threads_trab": thr,
                                "threads_ort": thr_ort, "n_max": n_max, "t_max_ms": t_max}))
        RES.setdefault("carga", {}).update(res)
        salvar_res()

    # sistema final: 2 réplicas da melhor configuração B (maior capacidade dentro do SLO
    # numa réplica; empate -> menos processos e threads)
    titulo("SISTEMA FINAL: 2 réplicas (CPUs 2,3 e 4,5), variante B, lote dinâmico")
    final = (max(candidatos, key=lambda c: c[:3])[3] if candidatos else
             {"de": "padrão", "procs": 1, "threads_trab": 1, "threads_ort": 2,
              "n_max": nB, "t_max_ms": 0.0})
    RES["config_final"] = final
    print(f"  escolhida a partir de: {final['de']}")
    nome = (f"FINAL: 2 réplicas x B lote N={final['n_max']} "
            f"({final['procs']} proc, ORT {final['threads_ort']} thr)")
    print(f"## {nome}", flush=True)
    with Servidor(B["modelo"], B["pre"], [REPLICA_0, REPLICA_1],
                  procs_por_replica=final["procs"], threads_trab=final["threads_trab"],
                  threads_ort=final["threads_ort"], n_max=final["n_max"],
                  t_max_ms=final["t_max_ms"]) as srv:
        mem = memoria_trabalhadores(srv)
        linhas = varrer(srv, nome, (800, 1200, 1600, 2000, 2400, 3200, 4000, 4800, 5600),
                        args, grav)
        # repetições no pico, para a variação entre rodadas
        reps = []
        for rep in range(1, 4):
            out, r = rodar_taxa(srv, PICO, args)
            grav.gravar(nome, PICO, rep, r)
            reps.append(out)
        # predições servidas sob carga (lotes de tamanho variável) x lote 1
        servidas: dict[int, set] = {}

        def fn_idx(i):
            servidas.setdefault(i, set()).add(srv.chamar(TEXTOS_TESTE[i]))

        out_pred, r = rodar_taxa(srv, PICO, args, fn=fn_idx, entradas=list(range(len(TEXTOS_TESTE))))
        grav.gravar(nome, PICO, 99, r)
        sess = sessao_onnx(B["modelo"], threads=2)
        ref1 = {i: int(sess.run(None, {"entrada": preprocess_numba(TEXTOS_TESTE[i])[None, :]})[0].argmax())
                for i in servidas}
        n_resp = sum(len(v) for v in servidas.values())
        divergentes = sum(1 for i, v in servidas.items() if v != {ref1[i]})
        # omissão coordenada: o mesmo servidor medido por um gerador FECHADO
        fechadas = [carga_fechada(srv.chamar, c, args.duracao, TEXTOS_TESTE) for c in (1, 2, 4, 8)]
        for fc in fechadas:
            print(f"  fechado, {fc['clientes']} clientes: vazão {fc['vazao_req_s']:.0f} req/s · "
                  f"p50 {fc['p50']:.2f} · p95 {fc['p95']:.2f} · p99 {fc['p99']:.2f} ms")
        res_final = {"config": srv.config, "memoria_trab_mb": mem, "linhas": linhas,
                     **capacidade(linhas), "repeticoes_pico": reps,
                     "pico_predicoes": {"chamados_distintos": len(servidas),
                                        "respostas": n_resp,
                                        "chamados_com_resposta_diferente_do_lote1": divergentes,
                                        "medicao": out_pred},
                     "fechado": fechadas}
    RES["carga_final"] = res_final
    salvar_res()

    # Afirmação 4 da IA: a variante do T02 com 2 réplicas x 2 processos, no pico
    titulo("CONFERÊNCIA: variante A (T02), 2 réplicas x 2 processos, a 1.600 req/s")
    nome = "A: 2 réplicas x 2 processos (afirmação 4 da IA)"
    with Servidor(A["modelo"], A["pre"], [REPLICA_0, REPLICA_1], procs_por_replica=2,
                  threads_trab=1, threads_ort=1, n_max=1) as srv:
        linhas = varrer(srv, nome, (800, 1200, PICO), args, grav)
        RES["carga_A_2replicas"] = {"config": srv.config, "linhas": linhas,
                                    **capacidade(linhas)}
    grav.fechar()
    salvar_res()


# --------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--duracao", type=float, default=8.0)
    ap.add_argument("--aquec", type=float, default=2.0)
    ap.add_argument("--so-final", action="store_true", help="pula as configurações isoladas")
    args = ap.parse_args()
    os.makedirs(ARTEFATOS, exist_ok=True)
    t0 = time.perf_counter()
    RES["contrato"] = dict(CONTRATO)
    RES["pico_req_s"] = PICO
    RES["custo_por_replica_mes_usd"] = custo_mensal(1)

    secao_ficha(args)
    am = secao_ponto_partida(args)
    lote = secao_lote(args, am)
    n_op = {k: v["n_dinamico_t0"] for k, v in lote.items()}
    # Na variante A a regra dá N = 1 (o pré-processamento sozinho já come metade do SLO):
    # medimos mesmo assim um lote N = 4 nela, para testar a afirmação 1 da IA.
    n_op["A_experimento"] = 4
    RES["lote_dinamico"] = {"N": n_op, "T_ms": 0.0}
    secao_qualidade(n_op)
    secao_carga(args, n_op)
    RES["tempo_total_s"] = time.perf_counter() - t0
    salvar_res()
    print(f"\ntempo total: {RES['tempo_total_s']:.0f} s")


if __name__ == "__main__":
    main()
