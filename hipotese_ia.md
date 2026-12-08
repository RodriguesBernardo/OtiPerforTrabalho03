# Hipótese da IA (registrada ANTES das medições do Trabalho 03)

- **Data:** 08/12/2026
- **Ferramenta / modelo:** Claude Code, modelo Claude Opus 5.5 (`claude-opus-5-5`)
- **Observação:** o mesmo assistente escreve o código de medição (`roda_trabalho03.py`).
  A resposta abaixo foi registrada antes de qualquer medição do Trabalho 03 e não foi editada depois.

## Prompt

> O serviço Tartaruga classifica chamados de suporte em P1..P4. Depois do Trabalho 02, ele roda
> com pré-processamento em Python puro (`preprocess_rapido`: n-gramas de 3 a 5 caracteres, hash md5
> memoizado e `np.bincount`) e um MLP destilado 4096 → 1024 → 1024 → 1024 → 4 quantizado em int8
> no ONNX Runtime. Um chamado por vez, a 2 threads, numa máquina limitada a 2 CPUs lógicas: p50 de
> 1,63 ms e p95 de 2,05 ms fim a fim, ou seja, 615 req/s por réplica; só o modelo leva 0,19 ms.
> A demanda de pico vai de 400 para 1.600 req/s, com o mesmo p95 ≤ 4 ms e o mesmo teto de
> US$ 150/mês. Cada réplica é uma instância de 2 vCPU a US$ 70/mês, então cabem no máximo
> 2 réplicas. Como servir esse pico dentro do contrato? Quanto espera de cada alternativa?

## Resposta (trecho relevante)

> Com o modelo a 0,19 ms de 1,63 ms, cerca de 88% do tempo é pré-processamento em Python, que
> segura o GIL. Duas réplicas precisam de 800 req/s cada, e hoje uma réplica atende um chamado
> por vez com um núcleo praticamente ocioso.
>
> 1. **Lote no modelo rende pouco.** Pela lei de Amdahl, mesmo com o modelo de custo zero o
>    ganho fim a fim é 1/(1 − 0,12) ≈ 1,13x: no máximo ~700 req/s por réplica. Use lote dinâmico
>    pequeno, se usar; não espere que ele resolva o pico.
> 2. **Threads não escalam.** Dois trabalhadores no mesmo processo disputam o GIL durante o
>    pré-processamento: a vazão máxima sobe no máximo ~10%.
> 3. **Processos escalam.** Rode 2 processos por réplica, um por vCPU, cada um com o ONNX Runtime
>    em 1 thread, atrás de uma fila. A vazão máxima de uma réplica deve subir pelo menos 1,6x
>    (≥ ~1.000 req/s), e com 2 réplicas o pico de 1.600 req/s fica com utilização de ~75–80% e
>    p95 abaixo de 4 ms.
> 4. **Ressalva:** em nuvem, "2 vCPU" costuma ser os dois hyperthreads de um único núcleo
>    físico. Nesse caso o segundo processo rende bem menos (espere 1,2–1,4x), e 2 réplicas
>    podem não bastar; aí a próxima alavanca é o próprio pré-processamento (por exemplo, o kernel
>    Numba, que muda o hash e exige retreino e nova verificação de qualidade).

## Afirmações mensuráveis (a conferir)

| # | Afirmação | Previsão |
|---|-----------|----------|
| 1 | Lote no modelo quase não muda a vazão fim a fim de uma réplica | ganho ≤ 1,13x (teto de Amdahl) |
| 2 | 2 threads no mesmo processo não escalam | vazão máxima ≤ 1,1x a de 1 thread |
| 3 | 2 processos por réplica escalam | vazão máxima ≥ 1,6x a de 1 processo |
| 4 | 2 réplicas × 2 processos atendem 1.600 req/s | p95 ≤ 4 ms a 1.600 req/s, utilização ~75–80% |
| 5 | Se as 2 vCPU forem hyperthreads do mesmo núcleo, o 2º processo rende pouco | 1,2–1,4x |
