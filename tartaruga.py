# -*- coding: utf-8 -*-
"""
Bancada `tartaruga` - Otimização de Performance / PUC Minas
==============================================================

Tartaruga é o serviço de triagem de chamados de suporte do cliente da
disciplina: recebe o texto de um chamado e devolve a prioridade (P1..P4).

Tudo roda em CPU. Nada é baixado da internet.

Uso típico:

    from tartaruga import Bancada, medir, resumo
    b = Bancada().preparar()          # gera dados + treina (~35 s em CPU)
    b.f1_fp32()                       # macro-F1 do baseline
    resumo("baseline", medir(lambda: b.responder_baseline(b.exemplo)))
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import random
import re
import statistics
import time
import warnings

import numpy as np
import torch
import torch.nn as nn

SEED = 42
N_CLASSES = 4
HASH_DIM = 4096          # dimensão do vetor de features (hashing trick)
HIDDEN = 2560            # largura das camadas ocultas
N_TICKETS = 3200
N_TREINO = 2400
N_VERIFICACAO = 4000     # chamados extras, para verificar qualidade
EPOCAS = 6
APRENDIZADO = 5e-4

PRIORIDADES = {0: "P1 · crítico", 1: "P2 · alto", 2: "P3 · médio", 3: "P4 · baixo"}

# --------------------------------------------------------------------------
# Geração dos chamados sintéticos
#
# O vocabulário de sinal é COMPARTILHADO entre classes vizinhas de propósito:
# sem isso o problema vira trivial (100% de acurácia) e não sobra espaço para
# discutir trade-off entre velocidade e qualidade. Há ainda 8% de ruído de
# rótulo, que impõe um teto de acurácia — como em qualquer base rotulada por
# humanos apressados.
# --------------------------------------------------------------------------
SINAIS = {
    0: ["fora do ar", "indisponivel", "producao parada", "perda de dados",
        "nao consigo acessar", "erro 500", "timeout total", "critico",
        "todos os usuarios afetados", "faturamento bloqueado"],
    1: ["lentidao", "intermitente", "as vezes falha", "demora muito",
        "fila acumulando", "erro esporadico", "servico degradado",
        "alguns usuarios afetados", "relatorio travando", "integracao instavel"],
    2: ["duvida sobre cobranca", "ajuste de cadastro", "permissao incorreta",
        "exportacao incompleta", "notificacao duplicada", "campo errado",
        "solicito alteracao", "divergencia de valor", "acesso de usuario"],
    3: ["sugestao de melhoria", "gostaria de saber", "pedido de treinamento",
        "falta documentacao", "elogio ao time", "quando sera lancado",
        "duvida de uso", "roadmap do produto", "feedback geral"],
}

NEUTRO = [
    "o time comercial foi acionado", "segue o numero do protocolo",
    "conforme conversamos por telefone", "o cliente relatou o ocorrido hoje",
    "estamos acompanhando o caso", "anexo o print da tela",
    "o ambiente e o de homologacao", "o modulo financeiro esta envolvido",
    "acesso feito pelo app mobile", "chamado aberto pelo portal web",
    "a api publica foi utilizada", "contrato enterprise ativo",
    "aguardo retorno o quanto antes", "obrigado pela atencao de sempre",
    "favor priorizar conforme o sla", "o usuario ja limpou o cache",
    "reproduzimos o comportamento em outra maquina",
    "a versao do navegador e a mais recente",
    "houve deploy na ultima terca feira",
    "o log completo esta disponivel no anexo",
]

# Chamado real quase sempre vem com log colado no fim. É o que faz o texto
# passar de 300 para ~1750 caracteres — e é onde o pré-processamento sangra.
LOG = [
    "2026 09 17 14 22 01 info request id 8f2a3b handler triage start",
    "2026 09 17 14 22 01 warn upstream latency 812 ms threshold 200 ms",
    "2026 09 17 14 22 02 error connection reset by peer retry 1 of 3",
    "2026 09 17 14 22 03 info cache miss key user profile 44120",
    "2026 09 17 14 22 03 debug payload size 18 kb encoding gzip",
]

_STOP_BASE = [
    "de", "a", "o", "que", "e", "do", "da", "em", "um", "para", "com", "nao",
    "uma", "os", "no", "se", "na", "por", "mais", "as", "dos", "como", "mas",
    "ao", "ele", "das", "seu", "sua", "ou", "quando", "muito", "nos", "ja",
    "eu", "tambem", "so", "pelo", "pela", "ate", "isso", "ela", "entre",
    "depois", "sem", "mesmo", "aos", "seus", "quem", "nas", "me", "esse",
    "eles", "voce", "essa", "num", "nem", "suas", "meu", "minha", "numa",
    "pelos", "elas", "qual", "nos",
]
# Repetida 4x de propósito: a lista de stopwords "cresceu com o tempo" e ninguém
# nunca a deduplicou. É o tipo de detalhe que só o profiler encontra.
STOPWORDS = _STOP_BASE * 4


def gerar_tickets_com_sinais(n=N_TICKETS, seed=SEED, ruido_rotulo=0.08):
    """Os mesmos chamados de `gerar_tickets`, com o que foi sorteado para cada um.

    Devolve uma lista de dicionários com `texto`, `texto_sem_log`, `rotulo`,
    `classe` (a classe verdadeira, antes do ruído de rótulo), `sinais` (as
    frases de sinal da classe), `sinal_vizinho` (frase de outra classe, ou
    None), `tem_log` e `gritando`. Serve às demonstrações de SLM do professor
    (fora da avaliação desde 25/10/2026): os sinais são a verdade do que
    importa no chamado.

    A sequência de chamadas ao `rng` é a mesma de sempre — os textos e rótulos
    são idênticos aos de `gerar_tickets` (conferido por hash).
    """
    rng = random.Random(seed)
    chamados = []
    for _ in range(n):
        y = rng.randrange(N_CLASSES)
        sinais = [rng.choice(SINAIS[y]) for _ in range(rng.randint(2, 4))]
        frases = list(sinais)
        vizinho = None
        if rng.random() < 0.45:                       # sinal de classe vizinha
            outra = rng.choice([c for c in range(N_CLASSES) if c != y])
            vizinho = rng.choice(SINAIS[outra])
            frases.append(vizinho)
        frases += [rng.choice(NEUTRO) for _ in range(rng.randint(28, 48))]
        rng.shuffle(frases)
        texto = ". ".join(frases) + "."
        sem_log = texto
        tem_log = rng.random() < 0.7
        if tem_log:
            texto += " " + " ".join(rng.choice(LOG)
                                    for _ in range(rng.randint(6, 14)))
        gritando = rng.random() < 0.25                # cliente que escreve gritando
        if gritando:
            texto, sem_log = texto.upper(), sem_log.upper()
        rotulo = (rng.randrange(N_CLASSES)
                  if rng.random() < ruido_rotulo else y)
        chamados.append({
            "texto": texto, "texto_sem_log": sem_log, "rotulo": rotulo,
            "classe": y, "sinais": sinais, "sinal_vizinho": vizinho,
            "tem_log": tem_log, "gritando": gritando,
        })
    return chamados


def gerar_tickets(n=N_TICKETS, seed=SEED, ruido_rotulo=0.08):
    """Devolve (textos, rotulos) determinísticos."""
    chamados = gerar_tickets_com_sinais(n, seed, ruido_rotulo)
    return [c["texto"] for c in chamados], [c["rotulo"] for c in chamados]


# --------------------------------------------------------------------------
# Pré-processamento
#
# Cinco variantes, em ordem de descoberta. As três
# primeiras produzem exatamente o mesmo vetor — e isso é conferido no notebook,
# não prometido no comentário. As duas últimas trocam o hash e exigem retreino.
#
#   preprocess_lento    o que está em produção hoje
#   preprocess_ingenuo  a "otimização" que qualquer um tentaria — e que PIORA
#   preprocess_rapido   a otimização real (memoização + bincount)
#   preprocess_turbo    troca o hash: mais rápida, mas MUDA a saída
#   preprocess_numba    laço compilado com Numba: bem mais rápida, MUDA a saída
# --------------------------------------------------------------------------
def preprocess_lento(texto):
    """Versão em produção. Cinco escolhas discutíveis, nenhuma delas absurda —
    é código que passa em revisão sem ninguém levantar a mão."""
    t = texto.lower()
    t = re.compile(r"[^a-z0-9 ]").sub(" ", t)   # (1) recompila a regex a cada chamada
    t = re.compile(r"\s+").sub(" ", t).strip()
    filtradas = []
    for p in t.split(" "):
        if p not in STOPWORDS:                  # (2) `in` sobre lista, não sobre set
            filtradas.append(p)
    limpo = ""
    for p in filtradas:                         # (3) concatenação de str em laço
        limpo = limpo + p + " "
    limpo = limpo.strip()
    vet = [0.0] * HASH_DIM
    for n in (3, 4, 5):
        for i in range(len(limpo) - n + 1):
            gram = limpo[i:i + n]
            h = int(hashlib.md5(gram.encode()).hexdigest(), 16)  # (4) md5 por n-grama
            vet[h % HASH_DIM] += 1.0
    norma = sum(v * v for v in vet) ** 0.5      # (5) norma em Python puro
    if norma > 0:
        vet = [v / norma for v in vet]
    return vet


_RE_SIMBOLO = re.compile(r"[^a-z0-9 ]")
_RE_ESPACO = re.compile(r"\s+")
_STOP_SET = frozenset(STOPWORDS)


def _limpar(texto):
    """Normalização compartilhada pelas variantes otimizadas."""
    t = _RE_ESPACO.sub(" ", _RE_SIMBOLO.sub(" ", texto.lower())).strip()
    return " ".join([p for p in t.split(" ") if p not in _STOP_SET])


def preprocess_ingenuo(texto):
    """A tentativa óbvia: regex pré-compilada, set no lugar da lista, sem
    concatenação em laço, e `ndarray` no lugar da lista Python.

    Corrige quatro dos cinco pontos do `preprocess_lento` e mesmo assim NÃO
    fica mais rápida, costuma ficar mais lenta. Duas razões:

    1. O md5 por n-grama domina o tempo. Consertar tudo em volta do gargalo
       não move o gargalo.
    2. `ndarray[i] += 1` num laço Python é MAIS caro que `lista[i] += 1`: cada
       acesso escalar paga criação de um objeto NumPy. NumPy é rápido em
       operação vetorizada, não em acesso elemento a elemento.
    """
    limpo = _limpar(texto)
    vet = np.zeros(HASH_DIM, dtype=np.float64)
    for n in (3, 4, 5):
        for i in range(len(limpo) - n + 1):
            gram = limpo[i:i + n]
            vet[int(hashlib.md5(gram.encode()).hexdigest(), 16) % HASH_DIM] += 1.0
    nrm = np.linalg.norm(vet)
    if nrm > 0:
        vet /= nrm
    return vet.astype(np.float32)


# Memória do hash. Os n-gramas se repetem muito entre chamados (o vocabulário
# de suporte é pequeno e os logs são quase idênticos), então o cache satura
# rápido: alguns milhares de entradas cobrem quase todo o tráfego.
_CACHE_BALDE: dict[str, int] = {}


def _balde(gram, _get=_CACHE_BALDE.get):
    """n-grama -> índice do balde, com memoização.

    O hash tem de ser DETERMINÍSTICO entre processos. O `hash()` embutido do
    Python não serve: é aleatorizado por processo (PYTHONHASHSEED), então o
    mesmo chamado geraria features diferentes em duas execuções, e um modelo
    treinado numa sessão responderia errado na seguinte.
    """
    b = _get(gram)
    if b is None:
        b = _CACHE_BALDE[gram] = int(
            hashlib.md5(gram.encode()).hexdigest(), 16) % HASH_DIM
    return b


def preprocess_rapido(texto):
    """Saída idêntica à do `preprocess_lento`, ~5x mais rápida.

    Duas mudanças que importam, nesta ordem de ganho:
      - memoizar o md5 (o gargalo que o profiler apontou);
      - acumular os baldes numa lista e contar de uma vez com `np.bincount`,
        trocando 5 mil acessos escalares por uma única operação vetorizada.
    """
    limpo = _limpar(texto)
    baldes = []
    anexar = baldes.append
    for n in (3, 4, 5):
        for i in range(len(limpo) - n + 1):
            anexar(_balde(limpo[i:i + n]))
    vet = np.bincount(np.asarray(baldes, dtype=np.int64),
                      minlength=HASH_DIM).astype(np.float64)
    nrm = np.linalg.norm(vet)
    if nrm > 0:
        vet /= nrm
    return vet.astype(np.float32)


def preprocess_turbo(texto):
    """Troca o md5 por crc32 (~20x mais barato por n-grama).

    ATENÇÃO: isto MUDA o vetor de features. Os n-gramas caem em baldes
    diferentes, então o modelo treinado com `preprocess_rapido` não vale mais
    — é preciso retreinar e reavaliar a qualidade. É o exemplo canônico de
    otimização que não preserva a semântica: o ganho é real, mas o preço é um
    novo ciclo de treino e um novo teste de qualidade, não zero.
    """
    import zlib
    b = _limpar(texto).encode()
    vet = np.zeros(HASH_DIM, dtype=np.float64)
    for n in (3, 4, 5):
        for i in range(len(b) - n + 1):
            vet[zlib.crc32(b[i:i + n]) % HASH_DIM] += 1.0
    nrm = np.linalg.norm(vet)
    if nrm > 0:
        vet /= nrm
    return vet.astype(np.float32)


# Numba não sabe chamar md5: dentro de uma função compilada só cabe aritmética
# sobre números. A versão compilada troca o hash por FNV-1a (32 bits), escrito
# à mão. Como a `turbo`, isso MUDA a saída; diferente da `turbo`, a troca rende
# muito. É o caso em que o trade-off é real — e só a medição de qualidade
# depois do retreino diz se vale.
_FNV_BASE = 2166136261
_FNV_PRIMO = 16777619
_KERNEL_NUMBA = None


def _contar_fnv_py(b, dim=HASH_DIM):
    """Referência em Python puro do kernel Numba. Mesma saída, ~100x mais lenta.

    Existe para provar que o kernel compilado faz o que diz (`np.array_equal`
    entre os dois é conferido no `medir_baseline.py`).
    """
    vet = np.zeros(dim, dtype=np.float64)
    for n in (3, 4, 5):
        for i in range(len(b) - n + 1):
            h = _FNV_BASE
            for j in range(i, i + n):
                h = ((h ^ int(b[j])) * _FNV_PRIMO) & 0xFFFFFFFF
            vet[h % dim] += 1.0
    return vet


def _kernel_numba():
    """Compila o kernel na primeira chamada (é aqui que o JIT cobra seu preço).

    Tudo em uint64 com máscara explícita: misturar inteiros sem sinal com
    inteiros com sinal faz o Numba promover para float64, e o hash quebra
    sem erro nenhum.
    """
    global _KERNEL_NUMBA
    if _KERNEL_NUMBA is None:
        from numba import njit

        @njit(cache=False)
        def contar(b, dim):
            base = np.uint64(_FNV_BASE)
            primo = np.uint64(_FNV_PRIMO)
            mascara = np.uint64(0xFFFFFFFF)
            dim_u = np.uint64(dim)
            vet = np.zeros(dim, dtype=np.float64)
            for n in range(3, 6):
                for i in range(b.shape[0] - n + 1):
                    h = base
                    for j in range(i, i + n):
                        h = ((h ^ np.uint64(b[j])) * primo) & mascara
                    vet[h % dim_u] += 1.0
            return vet

        _KERNEL_NUMBA = contar
    return _KERNEL_NUMBA


def preprocess_numba(texto):
    """Limpeza em Python + contagem de n-gramas compilada com Numba.

    ATENÇÃO: troca md5 por FNV-1a, então MUDA o vetor de features — exige
    retreino (`Bancada(preprocess=preprocess_numba)`) e nova verificação de
    qualidade. A primeira chamada inclui a compilação JIT: sem aquecimento,
    a medição sai absurda.
    """
    b = np.frombuffer(_limpar(texto).encode(), dtype=np.uint8)
    vet = _kernel_numba()(b, HASH_DIM)
    nrm = np.linalg.norm(vet)
    if nrm > 0:
        vet /= nrm
    return vet.astype(np.float32)


# --------------------------------------------------------------------------
# Resumo de chamado
#
# É um pedaço real do serviço: a tela do atendente mostra as palavras mais
# informativas do chamado antes de ele abrir o texto completo. Tem um gargalo
# que NÃO é o que a turma costuma apostar.
#
# --------------------------------------------------------------------------
def _pesos_idf(corpus):
    """IDF de cada termo do corpus."""
    df = {}
    for doc in corpus:
        for palavra in set(doc.lower().split()):
            df[palavra] = df.get(palavra, 0) + 1
    n = len(corpus)
    return {p: math.log(n / (1 + c)) for p, c in df.items()}


def resumir_chamado(texto, corpus, k=5):
    """As `k` palavras mais informativas do chamado, por TF-IDF."""
    idf = _pesos_idf(corpus)
    freq = {}
    for palavra in texto.lower().split():
        freq[palavra] = freq.get(palavra, 0) + 1
    escores = {p: c * idf.get(p, 0.0) for p, c in freq.items()}
    ordenado = sorted(escores.items(), key=lambda kv: (-kv[1], kv[0]))
    return [p for p, _ in ordenado[:k]]


class TartarugaNet(nn.Module):
    """MLP de 23,6 M parâmetros (94 MB em fp32).

    Deliberadamente denso: em inferência de amostra única, ler os 94 MB de
    pesos custa mais que a aritmética em cima deles. É esse desequilíbrio
    (memory-bound) que faz a quantização render tanto.
    """

    def __init__(self, din=HASH_DIM, h=HIDDEN, nc=N_CLASSES):
        super().__init__()
        self.rede = nn.Sequential(
            nn.Linear(din, h), nn.ReLU(),
            nn.Linear(h, h), nn.ReLU(),
            nn.Linear(h, h), nn.ReLU(),
            nn.Linear(h, nc),
        )

    def forward(self, x):
        return self.rede(x)


def treinar(modelo, X, y, epocas=EPOCAS, lr=APRENDIZADO, lote=64,
            logits_professor=None, temperatura=4.0, alfa=0.7):
    """Laço de treino da bancada (Adam + cosseno), em CPU.

    Com `logits_professor`, treina por destilação (Hinton et al., 2015): a
    perda mistura a entropia cruzada com o rótulo e a divergência KL contra as
    probabilidades "amolecidas" do professor, na proporção `alfa`.
    """
    otim = torch.optim.Adam(modelo.parameters(), lr=lr)
    agenda = torch.optim.lr_scheduler.CosineAnnealingLR(otim, T_max=epocas)
    perda = nn.CrossEntropyLoss()
    for _ in range(epocas):
        modelo.train()
        ordem = torch.randperm(len(X))
        for i in range(0, len(X), lote):
            idx = ordem[i:i + lote]
            otim.zero_grad()
            saida = modelo(X[idx])
            p = perda(saida, y[idx])
            if logits_professor is not None:
                t = temperatura
                kl = nn.functional.kl_div(
                    nn.functional.log_softmax(saida / t, dim=1),
                    nn.functional.softmax(logits_professor[idx] / t, dim=1),
                    reduction="batchmean") * t * t
                p = alfa * kl + (1 - alfa) * p
            p.backward()
            otim.step()
        agenda.step()
    modelo.eval()
    return modelo


def prever(modelo, X, lote=256):
    """Classes previstas para o tensor `X`, em lotes, sem grafo de gradiente."""
    modelo.eval()
    with torch.no_grad():
        return torch.cat([modelo(X[i:i + lote]).argmax(1)
                          for i in range(0, len(X), lote)]).numpy()


# --------------------------------------------------------------------------
# Instrumentação de medida
# --------------------------------------------------------------------------
def medir(fn, n=30, aquecimento=5, entradas=None):
    """Executa `fn` n vezes e devolve a lista de latências em milissegundos.

    O aquecimento existe porque as primeiras chamadas pagam custos que não se
    repetem (alocação de buffers, JIT, cache frio). Incluí-las na amostra
    contamina a estatística — é o erro nº 1 de benchmark caseiro.

    Com `entradas` (por exemplo, `b.textos_teste`), cada chamada recebe um
    chamado diferente, em rodízio: `fn(entradas[i])`. Sem `entradas`, roda
    `fn()` sempre igual. Um chamado repetido mede o ruído da máquina; chamados
    variados medem também a cauda que vem dos dados (texto curto ou longo, com
    ou sem log). As duas medidas são legítimas: digam qual usaram e por quê.
    """
    if entradas is None:
        def chamar(i):
            return fn()
    else:
        entradas = list(entradas)
        if not entradas:
            raise ValueError("`entradas` está vazia")

        def chamar(i):
            return fn(entradas[i % len(entradas)])
    for i in range(aquecimento):
        chamar(i)
    amostras = []
    for i in range(aquecimento, aquecimento + n):
        inicio = time.perf_counter()
        chamar(i)
        amostras.append((time.perf_counter() - inicio) * 1000.0)
    return amostras


def resumo(nome, amostras, largura=34):
    """Imprime e devolve p50, p95, p99 e CV das `amostras` (ms).

    Com n = 100, o p99 é praticamente o segundo maior valor: só leiam o p99
    com n >= 1.000 (o caso da medição sob carga).
    """
    p50 = statistics.median(amostras)
    p95, p99 = (float(v) for v in np.percentile(amostras, [95, 99]))
    cv = statistics.pstdev(amostras) / statistics.mean(amostras) * 100
    print(f"{nome:<{largura}} p50={p50:8.2f} ms  p95={p95:8.2f} ms  "
          f"p99={p99:8.2f} ms  CV={cv:5.1f}%  n={len(amostras)}")
    return {"nome": nome, "p50": p50, "p95": p95, "p99": p99, "cv": cv,
            "n": len(amostras)}


# --------------------------------------------------------------------------
# Qualidade sob orçamento
#
# Toda otimização que pode mudar a saída do modelo passa por aqui. "O F1 caiu
# 0,3 p.p." não é conclusão: num conjunto de teste de 800 chamados, isso pode
# ser ruído. A pergunta certa é se a queda está DENTRO do orçamento com
# confiança declarada — e a resposta tem três formas possíveis, não duas.
# --------------------------------------------------------------------------
def f1_macro(y, pred, nc=N_CLASSES):
    """Macro-F1 em NumPy puro (mesmo valor do scikit-learn, ~50x mais rápido).

    A velocidade importa no bootstrap, que recalcula o F1 milhares de vezes.
    """
    y = np.asarray(y, dtype=np.int64)
    p = np.asarray(pred, dtype=np.int64)
    cm = np.bincount(y * nc + p, minlength=nc * nc).reshape(nc, nc)
    vp = np.diag(cm).astype(np.float64)
    den = 2 * vp + (cm.sum(0) - vp) + (cm.sum(1) - vp)
    return float(np.mean(np.where(den > 0, 2 * vp / np.maximum(den, 1), 0.0)))


def f1_por_classe(y, pred, nc=N_CLASSES):
    """F1 de cada classe (P1..P4), na mesma conta do `f1_macro`.

    O macro-F1 é a média destes valores: uma queda pequena na média pode
    esconder uma queda grande em P1, a classe que o cliente mais teme errar.
    """
    y = np.asarray(y, dtype=np.int64)
    p = np.asarray(pred, dtype=np.int64)
    cm = np.bincount(y * nc + p, minlength=nc * nc).reshape(nc, nc)
    vp = np.diag(cm).astype(np.float64)
    den = 2 * vp + (cm.sum(0) - vp) + (cm.sum(1) - vp)
    return np.where(den > 0, 2 * vp / np.maximum(den, 1), 0.0)


def mcnemar(y, pred_ref, pred_novo):
    """Teste de McNemar exato: os dois modelos erram nos MESMOS chamados?

    Olha só os chamados em que os modelos discordam. Se o novo errasse e
    acertasse ao acaso, as discordâncias se dividiriam meio a meio; o p-valor
    mede quão improvável é a divisão observada.
    """
    y, a, b = (np.asarray(v) for v in (y, pred_ref, pred_novo))
    so_ref = int(np.sum((a == y) & (b != y)))
    so_novo = int(np.sum((a != y) & (b == y)))
    n = so_ref + so_novo
    if n == 0:
        p = 1.0
    else:
        k = min(so_ref, so_novo)
        p = min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)
    return {"so_ref_acerta": so_ref, "so_novo_acerta": so_novo, "p_valor": p}


def bootstrap_queda_f1(y, pred_ref, pred_novo, n=2000, confianca=0.95, seed=SEED):
    """Queda de macro-F1 (em p.p.) do novo frente à referência, com IC pareado.

    Pareado: cada reamostragem sorteia os MESMOS chamados para os dois
    modelos, então a variação de dificuldade entre chamados se cancela.
    """
    y, a, b = (np.asarray(v) for v in (y, pred_ref, pred_novo))
    rng = np.random.default_rng(seed)
    quedas = np.empty(n)
    for k in range(n):
        i = rng.integers(0, len(y), len(y))
        quedas[k] = (f1_macro(y[i], a[i]) - f1_macro(y[i], b[i])) * 100
    cauda = (1 - confianca) / 2 * 100
    inf, sup = np.percentile(quedas, [cauda, 100 - cauda])
    return {"queda_pp": (f1_macro(y, a) - f1_macro(y, b)) * 100,
            "ic_inf_pp": float(inf), "ic_sup_pp": float(sup), "confianca": confianca}


def veredito_qualidade(y, pred_ref, pred_novo, orcamento_pp=None, nome="variante",
                       imprimir=True):
    """Conclui sobre a qualidade em UMA de três frases.

    - DENTRO do orçamento: o limite superior do IC da queda está abaixo dele.
    - FORA do orçamento: até o limite inferior do IC passa dele.
    - INCONCLUSIVO: o IC cruza o orçamento — mais dados, ou outra técnica.
    """
    if orcamento_pp is None:
        orcamento_pp = CONTRATO["queda_max_f1_pp"]
    bs = bootstrap_queda_f1(y, pred_ref, pred_novo)
    mc = mcnemar(y, pred_ref, pred_novo)
    c = f"{bs['confianca']:.0%}"
    if bs["ic_sup_pp"] <= orcamento_pp:
        conclusao = "DENTRO"
        frase = (f"DENTRO do orçamento: com {c} de confiança, a queda de F1 é de no "
                 f"máximo {bs['ic_sup_pp']:.2f} p.p. (orçamento: {orcamento_pp:.2f}).")
    elif bs["ic_inf_pp"] > orcamento_pp:
        conclusao = "FORA"
        frase = (f"FORA do orçamento: com {c} de confiança, a queda de F1 passa de "
                 f"{bs['ic_inf_pp']:.2f} p.p. (orçamento: {orcamento_pp:.2f}).")
    else:
        conclusao = "INCONCLUSIVO"
        frase = (f"INCONCLUSIVO: o IC de {c} da queda ({bs['ic_inf_pp']:.2f} a "
                 f"{bs['ic_sup_pp']:.2f} p.p.) cruza o orçamento de {orcamento_pp:.2f}.")
    if imprimir:
        print(f"{nome}: queda de F1 {bs['queda_pp']:+.2f} p.p. · IC {c} "
              f"[{bs['ic_inf_pp']:+.2f}, {bs['ic_sup_pp']:+.2f}] · McNemar p={mc['p_valor']:.3f} "
              f"({mc['so_ref_acerta']} só a referência acerta, "
              f"{mc['so_novo_acerta']} só a variante)")
        print(f"  -> {frase}")
    return {"conclusao": conclusao, "frase": frase, **bs, "mcnemar": mc}


# --------------------------------------------------------------------------
# Compressão
# --------------------------------------------------------------------------
def podar(modelo, fracao):
    """Pruning NÃO estruturado: zera a `fracao` de pesos de menor magnitude.

    O tensor continua denso e do mesmo tamanho, então a multiplicação de
    matrizes em CPU custa exatamente o mesmo — não há ganho de latência sem
    kernel esparso. O ganho que existe é em disco comprimido (zeros comprimem
    bem). É a lição: "podei 50%" não quer dizer "ficou 2x mais rápido".
    """
    import copy
    from torch.nn.utils import prune
    m = copy.deepcopy(modelo)
    lineares = [(c, "weight") for c in m.modules() if isinstance(c, nn.Linear)]
    prune.global_unstructured(lineares, pruning_method=prune.L1Unstructured,
                              amount=fracao)
    for camada, nome in lineares:
        prune.remove(camada, nome)
    return m.eval()


def podar_estruturado(modelo, fracao):
    """Pruning ESTRUTURADO: remove neurônios inteiros das camadas ocultas.

    Mantém, em cada camada oculta, os neurônios cujas linhas de peso têm maior
    norma L2, e monta uma rede MENOR de verdade — por isso este sim fica mais
    rápido. Costuma perder mais qualidade que o não estruturado: um ajuste
    fino curto depois (`treinar(..., epocas=1, lr=1e-4)`) recupera parte.
    """
    velhas = [c for c in modelo.rede if isinstance(c, nn.Linear)]
    h_novo = max(1, int(round(velhas[0].out_features * (1 - fracao))))
    nova = TartarugaNet(din=velhas[0].in_features, h=h_novo,
                        nc=velhas[-1].out_features)
    novas = [c for c in nova.rede if isinstance(c, nn.Linear)]
    entrada = torch.arange(velhas[0].in_features)
    with torch.no_grad():
        for k, (v, n) in enumerate(zip(velhas, novas)):
            w = v.weight[:, entrada]
            if k < len(velhas) - 1:
                saida = torch.topk(w.norm(dim=1), h_novo).indices.sort().values
            else:
                saida = torch.arange(v.out_features)
            n.weight.copy_(w[saida])
            n.bias.copy_(v.bias[saida])
            entrada = saida
    return nova.eval()


def destilar(professor, X, y, h=512, epocas=EPOCAS, temperatura=4.0, alfa=0.7,
             seed=SEED):
    """Treina um aluno de largura `h` imitando o `professor` (destilação).

    Com h=512 o aluno tem ~3,6 M parâmetros (6,5x menos que o professor).
    """
    torch.manual_seed(seed)
    aluno = TartarugaNet(h=h)
    professor.eval()
    with torch.no_grad():
        alvo = torch.cat([professor(X[i:i + 256]) for i in range(0, len(X), 256)])
    return treinar(aluno, X, y, epocas, logits_professor=alvo,
                   temperatura=temperatura, alfa=alfa)


def tamanho_mb(modelo, comprimido=False):
    """Tamanho do `state_dict` em MB; com `comprimido`, depois de zlib.

    O comprimido é o que mostra o ganho do pruning não estruturado.
    """
    import io
    import zlib
    buf = io.BytesIO()
    torch.save(modelo.state_dict(), buf)
    dados = buf.getvalue()
    return len(zlib.compress(dados, 6) if comprimido else dados) / 1e6


# --------------------------------------------------------------------------
# Bancada
# --------------------------------------------------------------------------
class Bancada:
    """Monta dados + modelo e expõe as variantes do serviço."""

    def __init__(self, seed=SEED, n_tickets=N_TICKETS, epocas=EPOCAS,
                 verbose=True, preprocess=None):
        self.seed = seed
        self.n_tickets = n_tickets
        self.epocas = epocas
        self.verbose = verbose
        # Pré-processamento com que o modelo é treinado e servido. Trocar por
        # uma variante que MUDA a saída (turbo, numba) obriga a treinar de novo.
        self.preprocess = preprocess or preprocess_rapido
        self.modelo = None

    def _log(self, msg):
        if self.verbose:
            print(msg)

    def preparar(self, cache=None):
        """Gera os dados e treina o modelo (~35 s em CPU).

        Com `cache` (caminho de arquivo), carrega os pesos de lá se existirem e
        grava depois de treinar se não existirem. Ao lado fica `<cache>.json`
        com `seed`, `epocas`, `n_tickets` e a assinatura do `preprocess`; se
        não bater (ou faltar), avisa, treina de novo e sobrescreve o cache.
        """
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        random.seed(self.seed)
        torch.use_deterministic_algorithms(False)

        self.textos, rotulos = gerar_tickets(self.n_tickets, self.seed)
        self.rotulos = np.array(rotulos)
        self._log(f"chamados gerados: {len(self.textos)} "
                  f"(média de {np.mean([len(t) for t in self.textos]):.0f} caracteres)")

        t0 = time.perf_counter()
        X = np.stack([self.preprocess(t) for t in self.textos])
        self._log(f"featurização do conjunto: {time.perf_counter() - t0:.1f} s")

        self.X_treino = torch.tensor(X[:N_TREINO])
        self.y_treino = torch.tensor(self.rotulos[:N_TREINO])
        self.X_teste = torch.tensor(X[N_TREINO:])
        self.y_teste = torch.tensor(self.rotulos[N_TREINO:])
        self.textos_teste = self.textos[N_TREINO:]

        self.modelo = TartarugaNet()
        n_par = sum(p.numel() for p in self.modelo.parameters())
        self._log(f"modelo: {n_par/1e6:.2f} M parâmetros "
                  f"({n_par * 4 / 1e6:.0f} MB em fp32)")

        if cache and self._cache_vale(cache):
            self.modelo.load_state_dict(torch.load(cache, weights_only=True))
            self.modelo.eval()
            self._log(f"pesos carregados de {cache} (sem treino)")
        else:
            t0 = time.perf_counter()
            treinar(self.modelo, self.X_treino, self.y_treino, self.epocas)
            self._log(f"treino ({self.epocas} épocas): {time.perf_counter() - t0:.1f} s")
            if cache:
                os.makedirs(os.path.dirname(cache) or ".", exist_ok=True)
                torch.save(self.modelo.state_dict(), cache)
                with open(cache + ".json", "w", encoding="utf-8") as f:
                    json.dump(self._assinatura(), f)

        self.exemplo = self.textos_teste[0]
        self.x_exemplo = torch.tensor(self.preprocess(self.exemplo)).unsqueeze(0)
        return self

    def _assinatura(self):
        """O que define os pesos treinados. O `preprocess` é identificado pela
        SAÍDA em textos de sonda (não pelo nome): lento e rápido coincidem."""
        sondas = ("erro ao acessar o sistema de producao",
                  "duvida sobre a fatura do mes passado")
        h = hashlib.sha256()
        for texto in sondas:
            vet = np.asarray(self.preprocess(texto), dtype=np.float64)
            h.update(np.round(vet, 4).tobytes())
        return {"seed": self.seed, "epocas": self.epocas,
                "n_tickets": self.n_tickets, "preprocess": h.hexdigest()}

    def _cache_vale(self, cache):
        if not os.path.exists(cache):
            return False
        try:
            with open(cache + ".json", encoding="utf-8") as f:
                salvo = json.load(f)
        except (OSError, ValueError):
            salvo = None
        if salvo == self._assinatura():
            return True
        warnings.warn(f"cache {cache} sem assinatura ou de outra configuração: "
                      "treinando de novo", stacklevel=3)
        return False

    def verificacao(self, n=N_VERIFICACAO, seed=SEED + 1):
        """Conjunto de verificação de qualidade: (X, y), nunca usado no treino.

        Por que existe: com os 800 chamados de teste, o IC de 95% da queda de
        F1 tem ~2,5 p.p. de largura — mais que o orçamento de 1 p.p. inteiro.
        Qualquer otimização que mude a saída sai INCONCLUSIVA. Mais dados
        estreitam o IC (a largura cai com a raiz de n); 4.000 chamados levam a
        largura para ~1 p.p. Mesma semente para todas as variantes: as
        previsões ficam pareadas, chamado a chamado.
        """
        chave = (n, seed, self.preprocess)
        if getattr(self, "_verificacao", None) is None or self._verificacao[0] != chave:
            textos, rotulos = gerar_tickets(n, seed)
            X = torch.tensor(np.stack([self.preprocess(t) for t in textos]))
            self._verificacao = (chave, X, np.array(rotulos))
        return self._verificacao[1], self._verificacao[2]

    # ---------------------------------------------------------- variantes
    def responder_baseline(self, texto):
        """O serviço como está em produção hoje: lento no pré-processamento,
        e ainda por cima roda o modelo em modo treino, com grafo de gradiente."""
        vet = preprocess_lento(texto)
        x = torch.tensor([vet], dtype=torch.float32)
        self.modelo.train()
        logits = self.modelo(x)
        return int(logits.argmax(1).item())

    def responder_otimizado(self, texto):
        """Pré-processamento otimizado + modelo em modo de inferência."""
        vet = self.preprocess(texto)
        x = torch.from_numpy(vet).unsqueeze(0)
        self.modelo.eval()
        with torch.no_grad():
            return int(self.modelo(x).argmax(1).item())

    # ---------------------------------------------------------- qualidade
    def f1_fp32(self):
        return f1_macro(self.y_teste.numpy(), prever(self.modelo, self.X_teste))

    @staticmethod
    def f1_de(pred, y_verdadeiro):
        return f1_macro(y_verdadeiro, pred)

    # ---------------------------------------------------------- exportação
    def exportar_onnx(self, caminho="tartaruga.onnx"):
        os.makedirs(os.path.dirname(caminho) or ".", exist_ok=True)
        self.modelo.eval()
        torch.onnx.export(
            self.modelo, self.x_exemplo, caminho,
            input_names=["entrada"], output_names=["logits"],
            dynamic_axes={"entrada": {0: "lote"}, "logits": {0: "lote"}},
            opset_version=17, dynamo=False,
        )
        return caminho


# --------------------------------------------------------------------------
# Contrato de serviço
# --------------------------------------------------------------------------
DEMANDA_PICO_REQ_S = 400     # pico que o serviço precisa aguentar
DEMANDA_BLACK_FRIDAY_REQ_S = 4 * DEMANDA_PICO_REQ_S   # M3: 1.600 req/s, mesmo teto de custo
HORAS_MES = 730

CONTRATO = {
    "p95_ms": 4.0,               # latência fim a fim de um chamado
    "throughput_req_s": 400,     # vazão sustentada de UMA réplica
    "artefato_mb": 30.0,         # tamanho do modelo em disco
    "queda_max_f1_pp": 1.0,      # orçamento de qualidade
    "custo_mensal_usd": 150.0,   # conta de infra para atender o pico
}

# Preço de referência das contas de custo: instância de 2 vCPU sob demanda a
# US$ 0,096/hora (ordem de grandeza de c6i.large / e2-standard-2 em 2026). O
# número exato não importa; a razão entre cenários, sim.
PRECO_HORA_USD = 0.096


def custo_por_1k(throughput_req_s, preco_hora=PRECO_HORA_USD):
    """US$ por mil inferências, dado o throughput sustentado de uma réplica."""
    if throughput_req_s <= 0:
        return float("inf")
    return preco_hora / (throughput_req_s * 3600) * 1000


def replicas_para(throughput_req_s, demanda=DEMANDA_PICO_REQ_S):
    """Quantas réplicas são necessárias para atender a demanda de pico."""
    if throughput_req_s <= 0:
        return float("inf")
    return math.ceil(demanda / throughput_req_s)


def custo_mensal(throughput_req_s, demanda=DEMANDA_PICO_REQ_S,
                 preco_hora=PRECO_HORA_USD):
    """Conta mensal de infra para sustentar a demanda de pico.

    É esta a métrica que a diretoria enxerga. `US$/1k inferências` some no
    arredondamento quando o volume é pequeno; a conta do mês, não.
    """
    return replicas_para(throughput_req_s, demanda) * preco_hora * HORAS_MES


def avaliar_contrato(p95_ms=None, throughput=None, artefato_mb=None,
                     queda_f1_pp=None, demanda=DEMANDA_PICO_REQ_S):
    """Confere as dimensões informadas contra o CONTRATO e imprime o veredito.
    """
    linhas = []

    def checa(rotulo, valor, alvo, menor_melhor=True, unidade="", fmt="{:.2f}"):
        if valor is None:
            return
        ok = valor <= alvo if menor_melhor else valor >= alvo
        sinal = "≤" if menor_melhor else "≥"
        linhas.append((rotulo, fmt.format(valor) + unidade,
                       f"{sinal} " + fmt.format(alvo) + unidade,
                       "ATENDE" if ok else "VIOLA"))

    checa("p95 fim a fim", p95_ms, CONTRATO["p95_ms"], True, " ms")
    checa("throughput (1 réplica)", throughput, CONTRATO["throughput_req_s"],
          False, " req/s", "{:.0f}")
    checa("artefato em disco", artefato_mb, CONTRATO["artefato_mb"], True, " MB")
    checa("queda de macro-F1", queda_f1_pp, CONTRATO["queda_max_f1_pp"],
          True, " p.p.")
    if throughput:
        n = replicas_para(throughput, demanda)
        c = custo_mensal(throughput, demanda)
        linhas.append((f"custo mensal ({n} réplica{'s' if n > 1 else ''})",
                       f"US$ {c:,.0f}",
                       f"≤ US$ {CONTRATO['custo_mensal_usd']:,.0f}",
                       "ATENDE" if c <= CONTRATO["custo_mensal_usd"] else "VIOLA"))

    if not linhas:
        print("(nenhuma dimensão informada)")
        return False
    largura = max(len(l[0]) for l in linhas)
    print(f"{'dimensão':<{largura}}  {'medido':>14}  {'alvo':>16}  veredito")
    print("-" * (largura + 46))
    for rotulo, medido, alvo, veredito in linhas:
        print(f"{rotulo:<{largura}}  {medido:>14}  {alvo:>16}  {veredito}")
    return all(l[3] == "ATENDE" for l in linhas)


def sessao_onnx(caminho, threads=None):
    """Sessão do ONNX Runtime com opções explícitas.

    Deixar no padrão é a receita para medições irreprodutíveis: o pool de
    threads do ORT faz *spin-wait* enquanto espera trabalho, e duas sessões
    vivas na mesma máquina passam a disputar núcleo entre si — o que
    contamina qualquer comparação entre runtimes. Fixar o número de threads e
    desligar o spin custa um pouco de latência de pico e devolve medições que
    se pode comparar.
    """
    import onnxruntime as ort
    opcoes = ort.SessionOptions()
    opcoes.intra_op_num_threads = threads or min(4, os.cpu_count() or 1)
    opcoes.inter_op_num_threads = 1
    opcoes.add_session_config_entry("session.intra_op.allow_spinning", "0")
    return ort.InferenceSession(caminho, opcoes,
                                providers=["CPUExecutionProvider"])


# --------------------------------------------------------------------------
# Lote
# --------------------------------------------------------------------------
def curva_lote(fn, x, lotes=(1, 2, 4, 8, 16, 32, 64, 128, 256), n=100,
               aquecimento=10, imprimir=True):
    """Latência e vazão de `fn` para cada tamanho de lote.

    `fn` recebe um ndarray [lote, HASH_DIM]; `x` é UM exemplo [1, HASH_DIM].
    Lote maior quase sempre reduz o custo por item e aumenta a latência de
    cada chamada — o ponto de operação é o maior lote cujo p95 ainda cabe no
    contrato, contando o tempo que o chamado espera o lote encher.

    Mede só `fn` (em geral, o modelo). O p95 fim a fim do ponto de operação
    soma o pré-processamento e a espera para o lote se formar.
    """
    linhas = []
    for lote in lotes:
        xb = np.repeat(x, lote, axis=0)
        t = medir(lambda: fn(xb), n=n, aquecimento=aquecimento)
        p50 = statistics.median(t)
        linhas.append({"lote": lote, "p50_ms": p50,
                       "p95_ms": float(np.percentile(t, 95)),
                       "ms_item": p50 / lote, "req_s": lote * 1000 / p50})
    if imprimir:
        print(f"{'lote':>6}  {'p50 (ms)':>10}  {'p95 (ms)':>10}  {'ms/item':>9}  {'req/s':>9}")
        for l in linhas:
            print(f"{l['lote']:>6}  {l['p50_ms']:>10.2f}  {l['p95_ms']:>10.2f}  "
                  f"{l['ms_item']:>9.3f}  {l['req_s']:>9.0f}")
    return linhas


# --------------------------------------------------------------------------
# Carga concorrente
#
# Medir um pedido por vez (como no baseline) diz quanto custa UM chamado, não
# como o serviço se comporta quando vários chegam juntos. Sob carga aparecem a
# fila, a disputa por núcleo e o GIL — e é aí que o p99 se separa do p50.
# --------------------------------------------------------------------------
def carga_aberta(fn, taxa_req_s, duracao_s=10.0, trabalhadores=1, entradas=None,
                 aquecimento_s=1.0, poisson=True, seed=SEED, imprimir=True):
    """Gerador de carga de MALHA ABERTA: os pedidos chegam numa taxa fixa,
    estejam as respostas anteriores prontas ou não, como clientes reais.

    A latência de cada pedido conta a partir do instante em que ele DEVERIA
    ter chegado (o horário agendado), e não de quando começou a ser atendido.
    É isso que trata a omissão coordenada: num gerador fechado ("manda o
    próximo quando o anterior voltar"), um engasgo do serviço também segura o
    gerador, e os pedidos que teriam esperado na fila nunca são medidos.

    `fn` é a chamada ao serviço e roda em `trabalhadores` threads (a
    concorrência do serviço). Com `entradas`, cada pedido recebe um chamado,
    em rodízio. Threads disputam o GIL: para medir processos, um servidor HTTP
    ou outra máquina, `fn` é o cliente que faz a chamada e espera a resposta.
    Chegadas de Poisson por padrão (`poisson=False`: intervalos iguais). Os
    pedidos agendados nos primeiros `aquecimento_s` segundos não entram na
    estatística.

    Devolve as latências (ms, desde o horário agendado), o tempo de serviço
    (ms, só a execução de `fn`), a vazão atendida (req/s) e o atraso do
    próprio gerador. Se o atraso do gerador não for pequeno frente às
    latências, o gargalo medido é o gerador, não o serviço.
    """
    from concurrent.futures import ThreadPoolExecutor

    if taxa_req_s <= 0 or duracao_s <= 0:
        raise ValueError("taxa_req_s e duracao_s precisam ser positivos")
    if entradas is not None:
        entradas = list(entradas)
        if not entradas:
            raise ValueError("`entradas` está vazia")

    # Agenda das chegadas, em segundos desde o início.
    rng = np.random.default_rng(seed)
    total = aquecimento_s + duracao_s
    partes, fim_agenda = [], 0.0
    while fim_agenda < total:
        bloco = max(16, int(taxa_req_s * total))
        if poisson:
            intervalos = rng.exponential(1.0 / taxa_req_s, bloco)
        else:
            intervalos = np.full(bloco, 1.0 / taxa_req_s)
        bloco_abs = fim_agenda + np.cumsum(intervalos)
        partes.append(bloco_abs)
        fim_agenda = float(bloco_abs[-1])
    agenda = np.concatenate(partes)
    agenda = agenda[agenda < total]

    registros = [None] * len(agenda)

    def atender(k, agendado):
        inicio = time.perf_counter()
        if entradas is None:
            fn()
        else:
            fn(entradas[k % len(entradas)])
        registros[k] = (agendado, inicio, time.perf_counter())

    atrasos = [0.0] * len(agenda)
    futuros = []
    with ThreadPoolExecutor(max_workers=trabalhadores) as pool:
        # Sobe as threads antes de começar, para o custo de criá-las não cair
        # nos primeiros pedidos.
        for pronto in [pool.submit(time.sleep, 0.01) for _ in range(trabalhadores)]:
            pronto.result()
        t0 = time.perf_counter() + 0.05
        for k, rel in enumerate(agenda):
            alvo = t0 + rel
            espera = alvo - time.perf_counter()
            if espera > 0:
                time.sleep(espera)
            atrasos[k] = (time.perf_counter() - alvo) * 1000.0
            futuros.append(pool.submit(atender, k, alvo))
    for f in futuros:
        erro = f.exception()
        if erro is not None:
            raise erro

    inicio_janela = t0 + aquecimento_s
    medidos = [k for k, r in enumerate(registros) if r[0] >= inicio_janela]
    if not medidos:
        raise RuntimeError("nenhum pedido depois do aquecimento: aumente duracao_s")
    latencias = [(registros[k][2] - registros[k][0]) * 1000.0 for k in medidos]
    servico = [(registros[k][2] - registros[k][1]) * 1000.0 for k in medidos]
    # Vazão atendida: respostas que saíram dentro da janela de medição (de
    # qualquer pedido, inclusive da fila do aquecimento), por segundo.
    fim_janela = max(r[2] for r in registros)
    saidas = sum(1 for r in registros if r[2] >= inicio_janela)
    janela = fim_janela - inicio_janela
    vazao = saidas / janela if janela > 0 else float("inf")
    atraso_p99 = float(np.percentile([atrasos[k] for k in medidos], 99))
    if imprimir:
        resumo(f"carga {taxa_req_s:g} req/s, {trabalhadores} thr", latencias)
        print(f"  vazão atendida {vazao:,.0f} req/s · serviço p50 "
              f"{statistics.median(servico):.2f} ms · atraso do gerador p99 "
              f"{atraso_p99:.2f} ms")
        if atraso_p99 > 0.5 * statistics.median(latencias):
            print("  aviso: o gerador atrasou frente às latências; parte do que foi "
                  "medido é o próprio gerador disputando o GIL. Rodem o serviço em "
                  "outro processo e usem `fn` como cliente.")
    return {"taxa_req_s": taxa_req_s, "trabalhadores": trabalhadores,
            "n": len(medidos), "latencias_ms": latencias, "servico_ms": servico,
            "vazao_req_s": vazao, "atraso_gerador_p99_ms": atraso_p99}


# --------------------------------------------------------------------------
# Portão de performance
#
# A otimização que não é vigiada desfaz-se sozinha: a próxima dependência
# atualizada, o próximo "pequeno ajuste" no pré-processamento. O portão roda
# em toda mudança (CI) e reprova se o serviço violar o contrato OU piorar além
# da tolerância em relação à última medição aprovada.
# --------------------------------------------------------------------------
_MENOR_MELHOR = {"p95_ms": True, "throughput_req_s": False, "artefato_mb": True,
                 "queda_f1_pp": True}


def portao_performance(medido, referencia=None, tolerancia_pct=10.0,
                       contrato=None, imprimir=True):
    """Aprova ou reprova uma medição. Devolve (aprovado, lista_de_falhas).

    `medido` e `referencia` são dicionários com qualquer subconjunto de
    p95_ms, throughput_req_s, artefato_mb, queda_f1_pp. Num teste de CI:

        aprovado, falhas = portao_performance(medido, referencia)
        assert aprovado, falhas
    """
    contrato = contrato or CONTRATO
    alvo = {"p95_ms": contrato["p95_ms"],
            "throughput_req_s": contrato["throughput_req_s"],
            "artefato_mb": contrato["artefato_mb"],
            "queda_f1_pp": contrato["queda_max_f1_pp"]}
    falhas = []
    for chave, valor in medido.items():
        if chave not in _MENOR_MELHOR:
            continue
        menor = _MENOR_MELHOR[chave]
        if (valor > alvo[chave]) if menor else (valor < alvo[chave]):
            falhas.append(f"{chave}={valor:.2f} viola o contrato ({alvo[chave]:.2f})")
        if referencia and chave in referencia and chave != "queda_f1_pp":
            ref = referencia[chave]
            piora = (valor / ref - 1) * 100 if menor else (1 - valor / ref) * 100
            if piora > tolerancia_pct:
                falhas.append(f"{chave}={valor:.2f} piorou {piora:.0f}% frente à "
                              f"referência {ref:.2f} (tolerância {tolerancia_pct:.0f}%)")
    if imprimir:
        print("PORTÃO: APROVADO" if not falhas else "PORTÃO: REPROVADO")
        for f in falhas:
            print("  -", f)
    return not falhas, falhas


if __name__ == "__main__":
    b = Bancada().preparar()
    print(f"\nmacro-F1 do baseline: {b.f1_fp32():.4f}\n")
    resumo("baseline (produção hoje)",
           medir(lambda: b.responder_baseline(b.exemplo), n=20))
    resumo("otimizado",
           medir(lambda: b.responder_otimizado(b.exemplo), n=30))
