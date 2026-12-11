"""Varredura de configurações do fine-tuning, feita para rodar sozinha (por exemplo, à noite).

Cada configuração de `treinos/*.yaml` vira um treino separado, num processo próprio:
- **Isolamento:** um erro ou falta de memória da GPU num treino não derruba os outros; a
  memória da GPU é devolvida inteira ao fim de cada processo.
- **Retomada:** um treino com resultado salvo (`dados/varredura/<nome>/treino.json`) é pulado.
  Se a máquina desligar no meio, rodar de novo continua do próximo.
- **Sem gastar disco:** os modelos da varredura não são salvos, só as métricas. O vencedor é
  treinado de novo, salvando o modelo, depois de escolhido.
- **Conferência antes de começar:** GPU visível, pares existentes, espaço em disco e tempo
  estimado, para o erro aparecer agora e não às 3 da manhã.

**Como se escolhe o vencedor:** pelo acompanhamento (as ~1.200 buscas sintéticas de produtos
fora do treino), no melhor ponto entre as épocas. É uma amostra grande, que distingue
configurações próximas. O gabarito (12 + 6 consultas escritas à mão) é pequeno demais para
escolher entre muitas configurações: com tantas comparações, alguma ganharia por acaso. Ele
fica para confirmar só o vencedor. Treinos repetidos com outra semente mostram o tamanho do
ruído: uma diferença menor que ele não é diferença.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import yaml

CAMPOS = ("epocas", "taxa", "lote", "perda", "mini_lote", "negativos_dificeis", "semente", "registro")
# minutos por época com lote 16 numa RTX 5060 de 8 GB (medido: 2 épocas em 5,5 min); estimativa
MINUTOS_POR_EPOCA = {"mnrl": 3.0, "cached": 4.5}


def carregar_config(caminho: Path) -> list[dict]:
    """-> lista de treinos, cada um com o padrão aplicado e um `nome` único."""
    dados = yaml.safe_load(caminho.read_text(encoding="utf-8")) or {}
    padrao = dados.get("padrao", {})
    treinos, nomes = [], set()
    for t in dados.get("treinos", []):
        cfg = {**padrao, **t}
        if not cfg.get("nome"):
            raise ValueError(f"Treino sem nome em {caminho}: {t}")
        if cfg["nome"] in nomes:
            raise ValueError(f"Nome repetido em {caminho}: {cfg['nome']}")
        nomes.add(cfg["nome"])
        treinos.append(cfg)
    return treinos


def minutos_estimados(cfg: dict) -> float:
    base = MINUTOS_POR_EPOCA.get(cfg.get("perda", "mnrl"), 3.0) * cfg.get("epocas", 1)
    return base * (1.6 if cfg.get("negativos_dificeis") else 1.0) + 2  # +2: carregar e avaliar


def comando(cfg: dict, pares: Path, pasta: Path) -> list[str]:
    cmd = [sys.executable, "-m", "mini_lcm.cli", "treinar", "--pares", str(pares),
           "--saida", str(pasta / cfg["nome"]), "--sem-salvar"]
    for campo, opcao in (("epocas", "--epocas"), ("taxa", "--taxa"), ("lote", "--lote"), ("perda", "--perda"),
                         ("mini_lote", "--mini-lote"), ("semente", "--semente"), ("registro", "--registro")):
        if campo in cfg:
            cmd += [opcao, str(cfg[campo])]
    if cfg.get("negativos_dificeis"):
        cmd.append("--negativos-dificeis")
    return cmd


def conferir(treinos: list[dict], pares: Path, pasta: Path, avisar=print) -> list[str]:
    """Problemas que impediriam a varredura; lista vazia = pode começar."""
    problemas = []
    if not pares.exists():
        problemas.append(f"Pares não encontrados: {pares} (rode mini-lcm sinteticas montar)")
    try:
        import torch
        if not torch.cuda.is_available():
            problemas.append("GPU não visível para o PyTorch (python scripts/conferir_gpu.py)")
    except ImportError:
        problemas.append('PyTorch não instalado (pip install -e ".[gemma,treino]")')
    if any(t.get("registro") == "mlflow" for t in treinos):
        try:
            import mlflow  # noqa: F401
        except ImportError:
            problemas.append('MLflow não instalado (pip install -e ".[treino]") ou use registro: none')
    pasta.mkdir(parents=True, exist_ok=True)
    livre_gb = shutil.disk_usage(pasta).free / 1024**3
    if livre_gb < 5:
        problemas.append(f"Só {livre_gb:.1f} GB livres em {pasta}; deixe pelo menos 5 GB")
    faltam = [t for t in treinos if not (pasta / t["nome"] / "treino.json").exists()]
    minutos = sum(minutos_estimados(t) for t in faltam)
    avisar(f"{len(treinos)} treinos ({len(treinos) - len(faltam)} já feitos, {len(faltam)} a fazer) · "
           f"~{minutos / 60:.1f} h estimadas · {livre_gb:.0f} GB livres")
    return problemas


def melhor_epoca(resultado: dict) -> dict:
    """O ponto de maior NDCG@10 do acompanhamento entre as épocas (ou o 'depois')."""
    pontos = resultado.get("por_epoca") or []
    chave = next((k for p in pontos for k in p if k.endswith("ndcg@10")), None)
    if chave:
        p = max(pontos, key=lambda p: p.get(chave, -1))
        return {"epoca": p["epoca"], "ndcg@10": p[chave],
                "recall@10": next((v for k, v in p.items() if k.endswith("recall@10")), None)}
    d = resultado.get("depois", {})
    return {"epoca": resultado.get("epocas"), "ndcg@10": next((v for k, v in d.items() if k.endswith("ndcg@10")), None),
            "recall@10": next((v for k, v in d.items() if k.endswith("recall@10")), None)}


def rodar(caminho_config: Path, pares: Path, pasta: Path, avisar=print, executar=subprocess.run) -> list[dict]:
    treinos = carregar_config(caminho_config)
    problemas = conferir(treinos, pares, pasta, avisar)
    if problemas:
        raise RuntimeError("Não dá para começar:\n- " + "\n- ".join(problemas))
    for n, cfg in enumerate(treinos, 1):
        destino = pasta / cfg["nome"] / "treino.json"
        if destino.exists():
            avisar(f"[{n}/{len(treinos)}] {cfg['nome']}: já feito, pulando")
            continue
        avisar(f"[{n}/{len(treinos)}] {cfg['nome']}: começando {datetime.now():%H:%M} "
               f"(~{minutos_estimados(cfg):.0f} min)")
        inicio = time.time()
        r = executar(comando(cfg, pares, pasta), capture_output=True, text=True)
        minutos = (time.time() - inicio) / 60
        if r.returncode != 0 or not destino.exists():
            erro = (r.stderr or r.stdout or "")[-1500:]
            (pasta / cfg["nome"]).mkdir(parents=True, exist_ok=True)
            (pasta / cfg["nome"] / "erro.txt").write_text(erro, encoding="utf-8")
            avisar(f"[{n}/{len(treinos)}] {cfg['nome']}: FALHOU em {minutos:.0f} min (detalhes em erro.txt); seguindo")
            continue
        m = melhor_epoca(json.loads(destino.read_text(encoding="utf-8")))
        avisar(f"[{n}/{len(treinos)}] {cfg['nome']}: ok em {minutos:.0f} min · melhor NDCG@10 do acompanhamento "
               f"{m['ndcg@10']} na época {m['epoca']}")
    return resultados(treinos, pasta)


def resultados(treinos: list[dict], pasta: Path) -> list[dict]:
    saida = []
    for cfg in treinos:
        arq = pasta / cfg["nome"] / "treino.json"
        if arq.exists():
            r = json.loads(arq.read_text(encoding="utf-8"))
            saida.append({"nome": cfg["nome"], "cfg": cfg, "resultado": r, "melhor": melhor_epoca(r)})
        elif (pasta / cfg["nome"] / "erro.txt").exists():
            saida.append({"nome": cfg["nome"], "cfg": cfg, "erro": True})
    return saida


def relatorio(linhas: list[dict], titulo: str = "") -> str:
    ok = sorted((l for l in linhas if "melhor" in l), key=lambda l: -(l["melhor"]["ndcg@10"] or 0))
    antes = next((l["resultado"]["antes"] for l in ok if l["resultado"].get("antes")), {})
    base = next((v for k, v in antes.items() if k.endswith("ndcg@10")), None)
    saida = [f"# Varredura do fine-tuning{(' · ' + titulo) if titulo else ''}", "",
             "Seleção pelo acompanhamento (buscas sintéticas de produtos fora do treino), no melhor ponto "
             "entre as épocas. O gabarito confirma só o vencedor.", ""]
    if base is not None:
        saida += [f"Modelo original (antes de qualquer treino): NDCG@10 do acompanhamento = {base}", ""]
    saida += ["| Treino | Perda | Lote | Taxa | Neg. difíceis | Semente | Melhor época | NDCG@10 | recall@10 | min |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for l in ok:
        c, r, m = l["cfg"], l["resultado"], l["melhor"]
        saida.append(f"| {l['nome']} | {c.get('perda', 'mnrl')} | {c.get('lote')} | {c.get('taxa'):g} | "
                     f"{'sim' if c.get('negativos_dificeis') else 'não'} | {c.get('semente', 0)} | {m['epoca']} | "
                     f"{m['ndcg@10']} | {m['recall@10']} | {round(r.get('segundos', 0) / 60)} |")
    for l in linhas:
        if l.get("erro"):
            saida.append(f"| {l['nome']} | falhou (ver dados/varredura/{l['nome']}/erro.txt) | | | | | | | | |")
    # ruído entre sementes: mesma configuração, sementes diferentes
    grupos: dict[tuple, list[float]] = {}
    for l in ok:
        chave = tuple((k, l["cfg"].get(k)) for k in CAMPOS if k not in ("semente", "registro"))
        grupos.setdefault(chave, []).append(l["melhor"]["ndcg@10"])
    ruido = [max(v) - min(v) for v in grupos.values() if len(v) > 1]
    if ruido:
        saida += ["", f"**Ruído entre sementes** (mesma configuração, sorteio diferente): até {max(ruido):.3f} de "
                  "NDCG@10. Diferenças menores que isso entre configurações não são diferenças."]
    return "\n".join(saida) + "\n"
