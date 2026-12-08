import json, os, sys
import roda_trabalho03 as R
from servidor import Servidor

class Args: duracao = 8.0; aquec = 2.0

if __name__ == "__main__":
    R.fixar(R.CPUS_GERADOR)
    A = R.VARIANTES["A"]
    grav = R.Gravador(os.path.join("artefatos", "amostras_confere_A.csv.gz"))
    out = {}
    for nome, reps in (("A 2 processos, 1 réplica", [R.REPLICA_0]),
                       ("A 2 processos, 2 réplicas", [R.REPLICA_0, R.REPLICA_1])):
        print("##", nome, flush=True)
        with Servidor(A["modelo"], A["pre"], reps, procs_por_replica=2, threads_ort=1) as srv:
            taxas = (400, 600, 800) if len(reps) == 1 else (600, 800, 1000, 1200, 1600)
            out[nome] = R.varrer(srv, nome, taxas, Args, grav)
    grav.fechar()
    json.dump(out, open(os.path.join("artefatos", "resultados_confere_A.json"), "w", encoding="utf-8"), indent=2, ensure_ascii=False)
