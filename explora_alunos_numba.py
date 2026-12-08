# -*- coding: utf-8 -*-
from __future__ import annotations

import csv
import json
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
from prepara_numba import exportar_onnx, logits_ort, quantizar_onnx, referencia_fixa
from tartaruga import (N_VERIFICACAO, SEED, Bancada, TartarugaNet, destilar, f1_macro,
                       f1_por_classe, gerar_tickets, preprocess_numba, prever, sessao_onnx,
                       veredito_qualidade)

MODELOS = os.path.join("artefatos", "modelos")
RECEITAS = [   # (h, épocas)
    (1024, 6),     # a do T02 (já sabemos: FORA na verificação)
    (1024, 12),
    (1536, 6),
    (1536, 12),
]


def main():
    torch.set_num_threads(min(6, os.cpu_count() or 1))
    b = Bancada(preprocess=preprocess_numba, verbose=False).preparar(
        cache=os.path.join(MODELOS, "professor_numba.pt"))
    y_teste = b.y_teste.numpy()
    f1_prof_teste = f1_macro(y_teste, prever(b.modelo, b.X_teste))
    print(f"professor Numba fp32: macro-F1 no teste (800) = {f1_prof_teste:.4f}")

    textos, rotulos = gerar_tickets(N_VERIFICACAO, SEED + 1)
    y_ver, pred_ref, _ = referencia_fixa()
    X_ver = np.stack([preprocess_numba(t) for t in textos]).astype(np.float32)

    res = {"professor_f1_teste": f1_prof_teste, "receitas": []}
    for h, ep in RECEITAS:
        nome = f"aluno_numba_h{h}_e{ep}"
        cam_pt = os.path.join(MODELOS, f"{nome}.pt")
        t0 = time.perf_counter()
        if os.path.exists(cam_pt):
            aluno = TartarugaNet(h=h)
            aluno.load_state_dict(torch.load(cam_pt, weights_only=True))
            aluno.eval()
        else:
            aluno = destilar(b.modelo, b.X_treino, b.y_treino, h=h, epocas=ep)
            torch.save(aluno.state_dict(), cam_pt)
        treino_s = time.perf_counter() - t0
        f1_teste = f1_macro(y_teste, prever(aluno, b.X_teste))
        cam_onnx = os.path.join(MODELOS, f"{nome}_int8.onnx")
        tmp = cam_onnx + ".fp32.onnx"
        exportar_onnx(aluno, tmp)
        quantizar_onnx(tmp, cam_onnx)
        os.remove(tmp)
        pred = logits_ort(sessao_onnx(cam_onnx, threads=2), X_ver).argmax(1)
        vq = veredito_qualidade(y_ver, pred_ref, pred, 1.0, nome=f"{nome} (int8, verificação)")
        n_par = sum(p.numel() for p in aluno.parameters())
        linha = {"nome": nome, "h": h, "epocas": ep, "parametros_M": n_par / 1e6,
                 "treino_s": treino_s, "f1_teste_fp32": f1_teste,
                 "artefato_mb": os.path.getsize(cam_onnx) / 1e6,
                 "f1_verificacao_int8": f1_macro(y_ver, pred),
                 "f1_por_classe": f1_por_classe(y_ver, pred).tolist(),
                 "alteradas_vs_ref": int(np.sum(pred != pred_ref)), **vq}
        res["receitas"].append(linha)
        salvar_predicoes(os.path.join("artefatos", f"predicoes_{nome}_int8.csv"),
                         y_ver, pred_ref, pred)
        print(f"  {nome}: {n_par / 1e6:.1f} M par. · treino {treino_s:.0f} s · "
              f"F1 teste {f1_teste:.4f} · {linha['artefato_mb']:.1f} MB")
    escolhido = max(res["receitas"], key=lambda r: r["f1_teste_fp32"])
    res["escolhido_pelo_teste"] = escolhido["nome"]
    print(f"\nescolhido pelo F1 no TESTE: {escolhido['nome']} -> veredito na verificação: "
          f"{escolhido['conclusao']}")
    with open(os.path.join("artefatos", "resultados_alunos_numba.json"), "w",
              encoding="utf-8") as f:
        json.dump(res, f, indent=2, ensure_ascii=False, default=str)


if __name__ == "__main__":
    main()
