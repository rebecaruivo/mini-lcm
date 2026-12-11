"""Fine-tuning do EmbeddingGemma 2 com as buscas sintéticas (GPU local).

O treino em si é do sentence-transformers, que usa o PyTorch por baixo: ida, perda,
backpropagation e o passo do otimizador acontecem dentro de `trainer.train()`. Este módulo
cuida do que é decisão do projeto:

- **Dados:** os pares de `dados/sinteticas/pares.jsonl` (busca -> produto no formato do
  modelo). Os de `acompanhamento` não entram no treino.
- **Perda contrastiva** (MultipleNegativesRankingLoss): num lote de pares, cada busca deve
  ficar mais perto do seu produto do que dos produtos das outras buscas do lote.
- **Lote sem produto repetido** (BatchSamplers.NO_DUPLICATES): cada produto tem até 4 buscas.
  Se duas buscas do mesmo produto caíssem no mesmo lote, o produto de uma seria tratado como
  "errado" para a outra: um exemplo contraditório.
- **Taxa de aprendizado pequena e aquecimento** (warmup): o modelo já é bom; passos grandes
  logo no início o fariam esquecer o que sabe.
- **Codificador de imagem congelado:** só os pesos usados pelo texto aprendem. O transformer
  é compartilhado entre texto e imagem, então os vetores das fotos mudam mesmo assim e devem
  ser recalculados com o modelo ajustado.
- **Acompanhamento a cada época:** NDCG@10 e recall@10 das buscas de acompanhamento contra
  todos os produtos dos pares, antes do treino e ao fim de cada época. Se o treino melhora e o
  acompanhamento para de subir, é sobreajuste.
- **bf16 quando a GPU suporta** (RTX série 30 em diante): metade da memória por número nas
  contas, mais velocidade, mesma qualidade na prática.

A escolha da época e a comparação final usam o gabarito (conjuntos de escolha e de
conferência), não as buscas sintéticas.
"""

from __future__ import annotations

import json
import logging
from collections import Counter
from pathlib import Path

log = logging.getLogger(__name__)

MODELO_BASE = "google/embeddinggemma-2"


def carregar_pares(caminho: Path) -> tuple[list[dict], list[dict]]:
    """-> (pares de treino, pares de acompanhamento)."""
    treino, acompanhamento = [], []
    with open(caminho, encoding="utf-8") as f:
        for linha in f:
            p = json.loads(linha)
            (acompanhamento if p["conjunto"] == "acompanhamento" else treino).append(p)
    return treino, acompanhamento


def dados_de_acompanhamento(treino: list[dict], acompanhamento: list[dict]) -> tuple[dict, dict, dict]:
    """Buscas de acompanhamento contra TODOS os produtos dos pares (os de treino viram distratores).

    -> (consultas {id: texto}, corpus {id do produto: documento}, relevantes {id da consulta: {id do produto}}).
    """
    corpus = {p["item_id"]: p["documento"] for p in treino + acompanhamento}
    consultas, relevantes = {}, {}
    for n, p in enumerate(acompanhamento):
        qid = f"q{n}"
        consultas[qid] = p["consulta"]
        relevantes[qid] = {p["item_id"]}
    return consultas, corpus, relevantes


def resumo_dos_pares(treino: list[dict], acompanhamento: list[dict]) -> str:
    produtos = len({p["item_id"] for p in treino})
    tipos = Counter(p["tipo"] for p in treino)
    return (f"Treino: {len(treino)} pares de {produtos} produtos ({dict(tipos)}). "
            f"Acompanhamento: {len(acompanhamento)} pares de {len({p['item_id'] for p in acompanhamento})} produtos.")


def minerar_negativos(modelo, consultas: list[str], positivos: list[str], ids: list[str], prompt_consulta: str,
                      faixa: tuple[int, int] = (10, 50), semente: int = 0) -> list[str]:
    """Um negativo difícil por busca: um produto ERRADO que o modelo atual acha parecido.

    Para cada busca, os produtos são ordenados pela similaridade com ela, e o negativo é
    sorteado entre as posições `faixa` (padrão: da 10ª à 50ª), pulando o produto certo.
    Por que não a 1ª posição: as mais parecidas costumam ser produtos que também serviriam
    para a busca (falsos negativos: outra Draculaura, outra placa low profile); ensinar o
    modelo a afastá-los o confundiria. Da 10ª em diante, o produto é parecido, mas
    provavelmente errado.
    """
    import random

    import numpy as np

    docs = sorted(set(zip(ids, positivos)))
    doc_ids = [d[0] for d in docs]
    vd = modelo.encode([d[1] for d in docs], normalize_embeddings=True, batch_size=64, show_progress_bar=False)
    vq = modelo.encode(consultas, prompt=prompt_consulta, normalize_embeddings=True, batch_size=64,
                       show_progress_bar=False)
    sims = np.asarray(vq) @ np.asarray(vd).T
    rng = random.Random(semente)
    negativos = []
    for linha, certo in zip(sims, ids):
        ordem = [j for j in np.argsort(-linha) if doc_ids[j] != certo]
        janela = ordem[faixa[0]:faixa[1]] or ordem[-1:]
        negativos.append(docs[rng.choice(janela)][1])
    return negativos


def treinar(caminho_pares: Path, saida: Path, epocas: int = 1, taxa: float = 2e-5, lote: int = 64,
            semente: int = 0, modelo_base: str = MODELO_BASE, registro: str = "none", perda_nome: str = "mnrl",
            mini_lote: int = 16, negativos_dificeis: bool = False, salvar_modelo: bool = True,
            avisar=print) -> dict:
    """Treina e salva o modelo em `saida` (uma pasta por época em `saida/checkpoints`).

    perda_nome: "mnrl" (lote inteiro na memória) ou "cached" (CachedMultipleNegativesRankingLoss:
        o mesmo cálculo, feito em pedaços de `mini_lote`; permite lotes grandes, logo mais
        negativos por busca, numa GPU de pouca memória, ao custo de ~1,5x mais tempo).
    negativos_dificeis: acrescenta a cada par um produto errado parecido (`minerar_negativos`).
    salvar_modelo: False na varredura (só métricas, sem gastar disco).

    -> {"antes", "depois", "por_epoca", "gpu", "segundos", ...}.
    """
    import time

    inicio = time.time()
    try:
        import torch
        from datasets import Dataset
        from sentence_transformers import (SentenceTransformer, SentenceTransformerTrainer,
                                           SentenceTransformerTrainingArguments, losses)
        from sentence_transformers.evaluation import InformationRetrievalEvaluator
        from sentence_transformers.training_args import BatchSamplers
    except ImportError as e:
        raise RuntimeError('Instale as dependências do treino: pip install -e ".[gemma,treino]"') from e

    if not torch.cuda.is_available():
        raise RuntimeError("Sem GPU visível para o PyTorch. Confira com: python -c \"import torch; "
                           "print(torch.cuda.is_available(), torch.version.cuda)\"")
    gpu = torch.cuda.get_device_name(0)
    bf16 = torch.cuda.is_bf16_supported()

    treino, acompanhamento = carregar_pares(caminho_pares)
    if not treino:
        raise ValueError(f"Nenhum par de treino em {caminho_pares}")
    avisar(resumo_dos_pares(treino, acompanhamento))
    avisar(f"GPU: {gpu} · bf16: {bf16} · épocas: {epocas} · taxa: {taxa:g} · lote: {lote}")

    # Pesos em float32; as contas em bf16 (precisão mista) ficam com o Trainer (args.bf16).
    modelo = SentenceTransformer(modelo_base, config_kwargs={"audio_config": None}, device="cuda")
    congelados = 0
    for nome, parametro in modelo.named_parameters():
        if "vision" in nome:
            parametro.requires_grad = False
            congelados += parametro.numel()
    treinaveis = sum(p.numel() for p in modelo.parameters() if p.requires_grad)
    avisar(f"Parâmetros treináveis: {treinaveis / 1e6:.0f} milhões · congelados (imagem): {congelados / 1e6:.0f} milhões")

    prompt_consulta = modelo.prompts.get("SearchQuery", "")
    colunas = {"anchor": [p["consulta"] for p in treino], "positive": [p["documento"] for p in treino]}
    if negativos_dificeis:
        avisar("Minerando negativos difíceis com o modelo antes do treino...")
        colunas["negative"] = minerar_negativos(modelo, colunas["anchor"], colunas["positive"],
                                                [p["item_id"] for p in treino], prompt_consulta, semente=semente)
    dados = Dataset.from_dict(colunas)
    if perda_nome == "cached":
        perda = losses.CachedMultipleNegativesRankingLoss(modelo, mini_batch_size=mini_lote)
    else:
        perda = losses.MultipleNegativesRankingLoss(modelo)

    avaliador = None
    if acompanhamento:
        consultas, corpus, relevantes = dados_de_acompanhamento(treino, acompanhamento)
        avaliador = InformationRetrievalEvaluator(consultas, corpus, relevantes, name="acompanhamento",
                                                  query_prompt=prompt_consulta, ndcg_at_k=[10],
                                                  accuracy_at_k=[1, 10], precision_recall_at_k=[10],
                                                  mrr_at_k=[10], map_at_k=[10], show_progress_bar=False)

    def metricas() -> dict:
        if not avaliador:
            return {}
        r = avaliador(modelo)
        return {k.split("_", 1)[-1]: round(v, 4) for k, v in r.items()
                if k.endswith(("ndcg@10", "recall@10", "accuracy@1"))}

    antes = metricas()
    avisar(f"Acompanhamento antes do treino: {antes}")

    args = SentenceTransformerTrainingArguments(
        output_dir=str(saida / "checkpoints"),
        num_train_epochs=epocas,
        per_device_train_batch_size=lote,
        learning_rate=taxa,
        warmup_ratio=0.1,
        bf16=bf16,
        batch_sampler=BatchSamplers.NO_DUPLICATES,
        prompts={"anchor": prompt_consulta},
        eval_strategy="epoch" if avaliador else "no",
        save_strategy="epoch" if salvar_modelo else "no",
        save_only_model=True,  # sem o estado do otimizador: ~1,8 GB por época em vez de ~5 GB
        save_total_limit=3,
        logging_steps=20,
        seed=semente,
        # Registro de experimentos: "tensorboard" (curvas de perda e métricas, local) ou "mlflow"
        # (cada treino vira uma execução com parâmetros e métricas, para comparar treinos).
        report_to=registro,
        run_name=f"{saida.name}-{perda_nome}-ep{epocas}-lr{taxa:g}-lote{lote}" + ("-negdif" if negativos_dificeis else ""),
    )
    trainer = SentenceTransformerTrainer(model=modelo, args=args, train_dataset=dados, loss=perda,
                                         evaluator=avaliador)
    trainer.train()

    depois = metricas()
    avisar(f"Acompanhamento depois do treino: {depois}")
    por_epoca = [{"epoca": round(e["epoch"], 2), **{k.split("acompanhamento_", 1)[-1]: round(v, 4)
                  for k, v in e.items() if k.startswith("eval_acompanhamento_")
                  and k.endswith(("ndcg@10", "recall@10", "accuracy@1"))}}
                 for e in trainer.state.log_history if any(k.startswith("eval_acompanhamento_") for k in e)]
    saida.mkdir(parents=True, exist_ok=True)
    resultado = {"antes": antes, "depois": depois, "por_epoca": por_epoca, "gpu": gpu, "epocas": epocas,
                 "taxa": taxa, "lote": lote, "perda": perda_nome, "mini_lote": mini_lote,
                 "negativos_dificeis": negativos_dificeis, "semente": semente,
                 "pares_treino": len(treino), "pares_acompanhamento": len(acompanhamento),
                 "segundos": round(time.time() - inicio)}
    if salvar_modelo:
        modelo.save(str(saida))
        avisar(f"Modelo salvo em {saida}. Para usar: GEMMA_MODELO={saida} mini-lcm ...")
    (saida / "treino.json").write_text(json.dumps(resultado, ensure_ascii=False, indent=2), encoding="utf-8")
    return resultado
