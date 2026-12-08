# -*- coding: utf-8 -*-
"""Apoio às entregas: ficha de ambiente, memória do processo e dados brutos em CSV."""
import csv
import os
import platform
import subprocess
import sys
from importlib import metadata

_SIMD_DE_INTERESSE = ("SSE42", "AVX", "F16C", "FMA3", "AVX2", "AVX512F",
                      "AVX512_VNNI", "AVX512_BF16", "AVX512_FP16", "AMX_TILE",
                      "NEON", "ASIMD", "ASIMDDP", "SVE")


def _sysctl(chave):
    saida = subprocess.run(["sysctl", "-n", chave], capture_output=True,
                           text=True, timeout=5).stdout.strip()
    return saida or None


def _ler(caminho):
    with open(caminho, encoding="utf-8") as f:
        return f.read().strip()


def _cpu_modelo():
    sistema = platform.system()
    try:
        if sistema == "Linux":
            with open("/proc/cpuinfo", encoding="utf-8") as f:
                for linha in f:
                    if linha.startswith(("model name", "Model")):
                        return linha.split(":", 1)[1].strip()
        elif sistema == "Darwin":
            return _sysctl("machdep.cpu.brand_string")
        elif sistema == "Windows":
            import winreg
            chave = r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, chave) as k:
                return winreg.QueryValueEx(k, "ProcessorNameString")[0].strip()
    except Exception:
        pass
    return platform.processor() or platform.machine()


def _ram_gb():
    try:
        import psutil
        return f"{psutil.virtual_memory().total / 1024 ** 3:.1f} GB"
    except ImportError:
        pass
    try:
        if platform.system() == "Linux":
            with open("/proc/meminfo", encoding="utf-8") as f:
                return f"{int(f.readline().split()[1]) / 1024 ** 2:.1f} GB"
        if platform.system() == "Darwin":
            return f"{int(_sysctl('hw.memsize')) / 1024 ** 3:.1f} GB"
    except Exception:
        pass
    return ""


def _l3():
    try:
        if platform.system() == "Linux":
            base = "/sys/devices/system/cpu/cpu0/cache"
            for indice in sorted(os.listdir(base)):
                if _ler(f"{base}/{indice}/level") == "3":
                    return _ler(f"{base}/{indice}/size")
        elif platform.system() == "Darwin":
            valor = _sysctl("hw.l3cachesize")
            if valor and int(valor) > 0:
                return f"{int(valor) // 1024}K"
    except Exception:
        pass
    return ""


def _simd():
    """Extensões vetoriais que o NumPy detectou nesta CPU (vale em qualquer SO)."""
    try:
        try:
            from numpy._core._multiarray_umath import __cpu_features__ as recursos
        except ImportError:
            from numpy.core._multiarray_umath import __cpu_features__ as recursos
        return " ".join(r for r in _SIMD_DE_INTERESSE if recursos.get(r))
    except Exception:
        return ""


def _tentar(sonda):
    """Roda uma sonda opcional do ambiente. Falhas viram None."""
    try:
        return sonda()
    except Exception:
        return None


def _ambiente():
    if "google.colab" in sys.modules or "COLAB_RELEASE_TAG" in os.environ:
        return "Google Colab"
    if "KAGGLE_KERNEL_RUN_TYPE" in os.environ:
        return "Kaggle"
    return "máquina própria (confirme)"


def ficha_ambiente(mostrar=True, extras=None):
    """Devolve (e imprime) o que dá para detectar. Complete o resto à mão.

    `extras` acrescenta o que só vocês sabem, por exemplo
    `{"threads_ort": 2, "instancia": "e2-standard-2"}`. Os threads do ONNX
    Runtime são definidos por sessão (`sessao_onnx(..., threads=...)`), então
    não há como detectá-los aqui: informem em `extras`.
    """
    ficha = {"onde": _ambiente(), "cpu": _cpu_modelo(),
             "nucleos_logicos": os.cpu_count(), "ram": _ram_gb(),
             "l3": _l3(), "simd": _simd(),
             "sistema": platform.platform(), "python": platform.python_version()}
    try:
        import psutil
    except ImportError:
        psutil = None
        ficha["aviso"] = "sem psutil: núcleos físicos, frequência e energia à mão"
    if psutil is not None:
        # Cada ambiente expõe sondas diferentes (o Colab não tem bateria, por
        # exemplo): sonda que falha fica de fora, em vez de derrubar a ficha.
        ficha["nucleos_fisicos"] = _tentar(lambda: psutil.cpu_count(logical=False))
        freq = _tentar(psutil.cpu_freq)
        if freq:
            ficha["freq_mhz"] = (f"{freq.current:.0f} (máx. {freq.max:.0f})"
                                 if freq.max else f"{freq.current:.0f}")
        bateria = _tentar(getattr(psutil, "sensors_battery", lambda: None))
        if bateria is not None:
            ficha["energia"] = "na tomada" if bateria.power_plugged else "na bateria"
        ficha["cpu_ocupada_pct"] = _tentar(lambda: psutil.cpu_percent(interval=0.5))
    try:
        ficha["governador"] = _ler("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor")
    except OSError:
        pass
    for pacote in ("torch", "numpy", "numba", "onnx", "onnxruntime", "psutil"):
        try:
            ficha[pacote] = metadata.version(pacote)
        except metadata.PackageNotFoundError:
            ficha[pacote] = "não instalado"
    try:
        import torch
        ficha["threads_torch"] = torch.get_num_threads()
        ficha["threads_interop_torch"] = torch.get_num_interop_threads()
    except ImportError:
        pass
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        if var in os.environ:
            ficha[var] = os.environ[var]
    if extras:
        ficha.update(extras)
    if mostrar:
        for chave, valor in ficha.items():
            print(f"{chave:<22} {valor}")
    return ficha


def memoria_processo_mb():
    """Memória do processo em MB: RSS agora e pico desde que o processo começou.

    O pico é do processo inteiro. Para comparar variantes pelo pico, meçam
    cada uma num processo novo (um script por variante, ou reiniciando o
    kernel). Dentro do mesmo processo, comparem o RSS antes e depois de
    carregar o modelo e fazer uma inferência.
    """
    rss = pico = None
    try:
        import psutil
        info = psutil.Process().memory_info()
        rss = info.rss / 1e6
        if getattr(info, "peak_wset", None):          # Windows
            pico = info.peak_wset / 1e6
    except Exception:
        pass
    if pico is None:
        try:
            import resource
            maximo = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            # Linux informa em KB; macOS, em bytes.
            pico = maximo / 1e6 if sys.platform == "darwin" else maximo * 1024 / 1e6
        except ImportError:
            pass
    return {"rss_mb": rss, "pico_mb": pico}


def salvar_amostras(caminho, variantes):
    """variantes = {"nome": [latências em ms]}. Grava todas as amostras."""
    with open(caminho, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["variante", "i", "latencia_ms"])
        for nome, amostras in variantes.items():
            w.writerows((nome, i, a) for i, a in enumerate(amostras))


def salvar_predicoes(caminho, y, pred_referencia, pred_variante):
    """Grava y, pred_referencia e pred_variante (um chamado por linha)."""
    if not len(y) == len(pred_referencia) == len(pred_variante):
        raise ValueError("os três vetores precisam ter o mesmo tamanho")
    with open(caminho, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["y", "pred_referencia", "pred_variante"])
        w.writerows((int(a), int(b), int(c))
                    for a, b, c in zip(y, pred_referencia, pred_variante))
