# -*- coding: utf-8 -*-
"""Servidor do Tartaruga para o Trabalho 03: réplicas, trabalhadores e lote dinâmico.

Arquitetura (tudo numa máquina, cada réplica simulada por um conjunto de CPUs lógicas):

    gerador de carga (carga_aberta, processo principal, CPUs próprias)
        │  cliente síncrono: chamar(texto) -> classe
        ▼
    balanceador round-robin entre réplicas
        │
        ├── réplica 0: fila de pedidos ──► trabalhador(es)  (presos às CPUs da réplica)
        └── réplica 1: fila de pedidos ──► trabalhador(es)
                                              │
    fila de respostas  ◄──────────────────────┘   (uma thread despacha para cada cliente)

Cada trabalhador é um PROCESSO (o GIL não é compartilhado entre processos) e pode rodar
uma ou mais THREADS de atendimento (essas, sim, disputam o GIL do processo). Isso permite
comparar, com o mesmo código, 1 processo serial × 2 threads × 2 processos.

Lote dinâmico: o trabalhador pega um pedido (bloqueando), pré-processa na hora e, enquanto
o lote tem menos de N itens, pega o próximo pedido que já estiver na fila (T = 0) ou espera
por ele até T ms depois do primeiro. O PRÉ-PROCESSAMENTO ACONTECE NA CHEGADA de cada pedido
ao trabalhador, sobreposto à formação do lote; o modelo roda uma vez por lote.
"""
from __future__ import annotations

import itertools
import multiprocessing as mp
import os
import queue
import threading
import time
from concurrent.futures import Future

_PARE = None   # sentinela de desligamento


def _atender(fila_req, fila_resp, pre, sessao, n_max, t_max_ms, idx):
    """Laço de atendimento de UMA thread do trabalhador."""
    import numpy as np
    eco = pre is None
    while True:
        item = fila_req.get()
        if item is _PARE:
            fila_req.put(_PARE)           # devolve para as outras threads do processo
            return
        t_ini = time.perf_counter()
        ids = [item[0]]
        vets = None if eco else [pre(item[1])]
        parar = False
        limite = t_ini + t_max_ms / 1000.0
        while len(ids) < n_max:
            try:
                if t_max_ms > 0:
                    resto = limite - time.perf_counter()
                    if resto <= 0:
                        break
                    item = fila_req.get(timeout=resto)
                else:
                    item = fila_req.get_nowait()
            except queue.Empty:
                break
            if item is _PARE:
                fila_req.put(_PARE)
                parar = True
                break
            ids.append(item[0])
            if not eco:
                vets.append(pre(item[1]))
        if eco:
            preds = [0] * len(ids)
        else:
            x = np.stack(vets) if len(vets) > 1 else vets[0][None, :]
            preds = sessao.run(None, {"entrada": x})[0].argmax(1).tolist()
        ocupado = time.perf_counter() - t_ini
        fila_resp.put((idx, len(ids), ocupado, list(zip(ids, preds))))
        if parar:
            return


def _processo_trabalhador(idx, cpus, modelo, preprocess, threads_ort, threads_trab,
                          n_max, t_max_ms, fila_req, fila_resp, pronto):
    """Corpo de um processo trabalhador (spawn: importa tudo de novo)."""
    if cpus:
        import psutil
        psutil.Process().cpu_affinity(list(cpus))
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    import numpy as np
    import tartaruga as T

    if preprocess == "eco":
        pre, sessoes = None, [None] * threads_trab
    else:
        pre = getattr(T, preprocess)
        sessoes = [T.sessao_onnx(modelo, threads=threads_ort) for _ in range(threads_trab)]
        # Aquecimento: compila o kernel Numba (JIT) ou enche a memória do md5, como num
        # servidor que já está no ar; roda o modelo nos tamanhos de lote possíveis.
        textos, _ = T.gerar_tickets(T.N_TICKETS, T.SEED)
        for t in textos[:T.N_TREINO]:
            pre(t)
        x = np.stack([pre(t) for t in textos[:max(8, n_max)]])
        for s in sessoes:
            for k in sorted({1, 2, 4, 8, n_max}):
                s.run(None, {"entrada": x[:k]})
    pronto.put(idx)

    threads = [threading.Thread(target=_atender, daemon=True,
                                args=(fila_req, fila_resp, pre, sessoes[k], n_max,
                                      t_max_ms, idx))
               for k in range(threads_trab)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()


class Servidor:
    """Sobe as réplicas e expõe `chamar(texto)`, o cliente síncrono do gerador de carga.

    replicas: lista de conjuntos de CPUs lógicas, um por réplica (ex.: [[2, 3], [4, 5]]).
    procs_por_replica: processos trabalhadores em cada réplica (todos presos às CPUs dela).
    threads_trab: threads de atendimento por processo (disputam o GIL do processo).
    threads_ort: intra_op_num_threads de cada sessão do ONNX Runtime.
    n_max, t_max_ms: lote dinâmico (fecha com N itens ou T ms depois do primeiro).
    preprocess: nome da função em tartaruga ("preprocess_rapido", "preprocess_numba") ou
                "eco" (devolve na hora: mede só o custo de ida e volta do servidor).
    """

    def __init__(self, modelo, preprocess, replicas, procs_por_replica=1, threads_trab=1,
                 threads_ort=1, n_max=1, t_max_ms=0.0):
        self.config = {"modelo": os.path.basename(modelo) if modelo else None,
                       "preprocess": preprocess, "replicas": [list(r) for r in replicas],
                       "procs_por_replica": procs_por_replica, "threads_trab": threads_trab,
                       "threads_ort": threads_ort, "n_max": n_max, "t_max_ms": t_max_ms}
        ctx = mp.get_context("spawn")
        self._filas = [ctx.Queue() for _ in replicas]
        self._resp = ctx.Queue()
        pronto = ctx.Queue()
        self._procs = []
        idx = 0
        for r, cpus in enumerate(replicas):
            for _ in range(procs_por_replica):
                p = ctx.Process(target=_processo_trabalhador, daemon=True,
                                args=(idx, list(cpus), modelo, preprocess, threads_ort,
                                      threads_trab, n_max, t_max_ms, self._filas[r],
                                      self._resp, pronto))
                p.start()
                self._procs.append(p)
                idx += 1
        for _ in self._procs:
            pronto.get(timeout=300)
        self.pids = [p.pid for p in self._procs]
        self._pend: dict[int, Future] = {}
        self._ids = itertools.count()
        self._trava = threading.Lock()
        self._lotes: list[int] = []
        self._ocupado = [0.0] * len(self._procs)
        self._despachante = threading.Thread(target=self._despachar, daemon=True)
        self._despachante.start()

    def _despachar(self):
        while True:
            msg = self._resp.get()
            if msg is _PARE:
                return
            idx, tam, ocupado, pares = msg
            with self._trava:
                self._lotes.append(tam)
                self._ocupado[idx] += ocupado
            for i, pred in pares:
                self._pend.pop(i).set_result(pred)

    def chamar(self, texto):
        """Envia um chamado e espera a classe (cliente síncrono)."""
        i = next(self._ids)
        fut = Future()
        self._pend[i] = fut
        self._filas[i % len(self._filas)].put((i, texto))
        return fut.result()

    def estatisticas(self):
        """Snapshot dos lotes atendidos e do tempo ocupado por trabalhador (s)."""
        with self._trava:
            return list(self._lotes), list(self._ocupado)

    def fechar(self):
        for f in self._filas:
            f.put(_PARE)
        for p in self._procs:
            p.join(timeout=10)
            if p.is_alive():
                p.terminate()
        self._resp.put(_PARE)
        self._despachante.join(timeout=5)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.fechar()
