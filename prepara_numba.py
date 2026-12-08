# -*- coding: utf-8 -*-
"""Variante Numba do Trabalho 03: retreino + destilação + ONNX int8 + veredito de qualidade.

O preprocess_numba troca o hash (md5 -> FNV-1a), então o vetor de features muda e o
modelo do Trabalho 02 não vale mais para ele. Refazemos a mesma receita do T02 sobre as
novas features:

    1. professor fp32 (4096 -> 2560 x3 -> 4), mesmo treino da bancada (6 épocas, semente 42);
    2. aluno destilado h=1024 (T=4, alfa=0,7, 6 épocas), só com os 2.400 chamados de treino;
    3. exportação ONNX (opset 17, lote dinâmico) e quantize_dynamic do ONNX Runtime (QInt8).

A qualidade é conferida contra a REFERÊNCIA FIXA: o modelo fp32 original do Trabalho 01
(preprocess_rapido), nos 4.000 chamados de verificação (semente 43). As predições da
referência vêm do Trabalho 02 (artefatos/predicoes_t02_destilado_h1024_onnx_int8.csv,
coluna pred_referencia); conferimos que os rótulos batem chamado a chamado.

    python prepara_numba.py
"""
from __future__ import annotations

import csv
import json
import logging
import os
import sys
import time
import warnings

for _fluxo in (sys.stdout, sys.stderr):
    try:
        _fluxo.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError):
        pass
warnings.filterwarnings("ignore")

import numpy as np
import torch

from coleta import salvar_predicoes
from tartaruga import (N_VERIFICACAO, SEED, Bancada, destilar, f1_macro,
                       f1_por_classe, gerar_tickets, preprocess_numba, prever,
                       sessao_onnx, veredito_qualidade)

ARTEFATOS = "artefatos"
MODELOS = os.path.join(ARTEFATOS, "modelos")
ORCAMENTO_PP = 1.0
H_ALUNO = 1024


def exportar_onnx(modelo, caminho, din=4096):
    modelo.eval()
    torch.onnx.export(modelo, torch.zeros(1, din), caminho,
                      input_names=["entrada"], output_names=["logits"],
                      dynamic_axes={"entrada": {0: "lote"}, "logits": {0: "lote"}},
                      opset_version=17, dynamo=False)


def quantizar_onnx(origem, destino):
    from onnxruntime.quantization import QuantType, quantize_dynamic
    logging.getLogger().setLevel(logging.ERROR)
    quantize_dynamic(origem, destino, weight_type=QuantType.QInt8, per_channel=False)


def logits_ort(sessao, X, lote=256):
    return np.concatenate([sessao.run(None, {"entrada": X[i:i + lote]})[0]
                           for i in range(0, len(X), lote)])


def referencia_fixa():
    caminho = os.path.join(ARTEFATOS, "predicoes_t02_destilado_h1024_onnx_int8.csv")
    with open(caminho, encoding="utf-8") as f:
        linhas = list(csv.DictReader(f))
    return (np.array([int(l["y"]) for l in linhas]),
            np.array([int(l["pred_referencia"]) for l in linhas]),
            np.array([int(l["pred_variante"]) for l in linhas]))


def main():
    os.makedirs(MODELOS, exist_ok=True)
    torch.set_num_threads(min(6, os.cpu_count() or 1))
    res = {}

    # 1. professor fp32 sobre as features Numba (cache com assinatura do preprocess)
    t0 = time.perf_counter()
    b = Bancada(preprocess=preprocess_numba).preparar(
        cache=os.path.join(MODELOS, "professor_numba.pt"))
    res["professor_s"] = time.perf_counter() - t0

    # 2. aluno destilado h=1024
    cam_aluno = os.path.join(MODELOS, f"destilado_h{H_ALUNO}_numba.pt")
    t0 = time.perf_counter()
    if os.path.exists(cam_aluno):
        from tartaruga import TartarugaNet
        aluno = TartarugaNet(h=H_ALUNO)
        aluno.load_state_dict(torch.load(cam_aluno, weights_only=True))
        aluno.eval()
    else:
        aluno = destilar(b.modelo, b.X_treino, b.y_treino, h=H_ALUNO)
        torch.save(aluno.state_dict(), cam_aluno)
    res["destilacao_s"] = time.perf_counter() - t0

    # 3. ONNX + int8, para o aluno e para o próprio professor
    artefatos = {}
    for nome, modelo in (("destilado_h1024_numba_int8", aluno),
                         ("professor_numba_int8", b.modelo)):
        tmp = os.path.join(MODELOS, f"_{nome}_fp32.onnx")
        final = os.path.join(MODELOS, f"{nome}.onnx")
        exportar_onnx(modelo, tmp)
        quantizar_onnx(tmp, final)
        os.remove(tmp)
        artefatos[nome] = {"arquivo": final, "mb": os.path.getsize(final) / 1e6}
        print(f"artefato: {final} ({artefatos[nome]['mb']:.2f} MB)")
    res["artefatos"] = artefatos

    # 4. qualidade no conjunto de verificação (4.000, semente 43)
    textos, rotulos = gerar_tickets(N_VERIFICACAO, SEED + 1)
    y = np.array(rotulos)
    y_ref, pred_ref, pred_t02 = referencia_fixa()
    assert np.array_equal(y, y_ref), "rótulos da verificação não batem com o T02"
    X_ver = np.stack([preprocess_numba(t) for t in textos]).astype(np.float32)

    preds = {nome: logits_ort(sessao_onnx(a["arquivo"], threads=2), X_ver).argmax(1)
             for nome, a in artefatos.items()}
    pred_prof = prever(b.modelo, torch.from_numpy(X_ver))
    pred_aluno = prever(aluno, torch.from_numpy(X_ver))

    print(f"\nreferência fixa (fp32 do T01, preprocess_rapido): macro-F1 {f1_macro(y, pred_ref):.4f}")
    qual = {}
    for nome, pred in (("professor_numba_fp32", pred_prof),
                       ("professor_numba_int8", preds["professor_numba_int8"]),
                       ("destilado_h1024_numba_fp32", pred_aluno),
                       ("destilado_h1024_numba_int8", preds["destilado_h1024_numba_int8"]),
                       ("t02_destilado_h1024_int8", pred_t02)):
        vq = veredito_qualidade(y, pred_ref, pred, ORCAMENTO_PP, nome=nome)
        qual[nome] = {"f1": f1_macro(y, pred),
                      "f1_por_classe": f1_por_classe(y, pred).tolist(),
                      "alteradas_vs_ref": int(np.sum(pred != pred_ref)), **vq}
    qual["referencia_fp32_t01"] = {"f1": f1_macro(y, pred_ref),
                                   "f1_por_classe": f1_por_classe(y, pred_ref).tolist()}
    res["qualidade"] = qual
    for nome, pred in preds.items():
        salvar_predicoes(os.path.join(ARTEFATOS, f"predicoes_{nome}.csv"), y, pred_ref, pred)
    with open(os.path.join(ARTEFATOS, "resultados_numba.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, ensure_ascii=False, default=str)
    print("\nsalvo em artefatos/resultados_numba.json")


if __name__ == "__main__":
    main()
