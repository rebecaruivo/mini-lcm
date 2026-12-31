"""Linha de comando.

    mini-lcm inspecionar Toys_and_Games   # nomes de categoria, para escrever os filtros
    mini-lcm importar                 # todas as categorias de categorias.yaml
    mini-lcm importar --categoria bonecas
    mini-lcm indexar                  # gera os embeddings que faltam
    mini-lcm buscar "draculaura antiga" --categoria bonecas --preco-max 200 --condicao usado

    Avaliação (notas de 0 a 3; ver docs/decisoes.md):
    mini-lcm rotular "boneca gótica" --categoria bonecas --perfil "colecionadora adulta"   # passo 1: você
    mini-lcm julgar --apenas-rotulados    # passo 2: a IA julga os mesmos pares
    mini-lcm concordancia                 # passo 3: kappa ponderado + intervalo de confiança
    mini-lcm revisar                      # passo 4: você arbitra as discordâncias
    mini-lcm julgar "outra busca" --categoria bonecas   # escala: só a IA
    mini-lcm auditar --amostra 30         # confere uma amostra do que só a IA julgou
    mini-lcm avaliar --fonte combinado    # recall@10, MRR e NDCG@10 de cada modo
    mini-lcm avaliar --pesos 0.7,1 --comparar 0.7,1   # a diferença entre dois pesos é acaso?

    mini-lcm sondar "monster high" barbie --categoria bonecas   # teste rápido sem rótulos

    Fase 2 (personalização):
    mini-lcm usuarios --categoria bonecas               # quem tem mais histórico
    mini-lcm perfil USUARIO --categoria bonecas         # histórico + recomendações com o motivo
    mini-lcm buscar "boneca" --categoria bonecas --usuario USUARIO   # busca reordenada pelo gosto
    mini-lcm rotular --lote avaliacao/consultas-escolha.yaml --html avaliacao/rotular-escolha.html   # página com fotos
    mini-lcm importar-notas ~/Downloads/notas-rotulagem.json
    mini-lcm avaliar-recomendacao --categoria bonecas --curva        # avaliação temporal
    mini-lcm avaliar-recomendacao --categoria bonecas --escolha --janela-dias 90   # escolher parâmetro
    mini-lcm graficos avaliacao/resultados/comparacao-gemma.txt   # NDCG por peso da imagem, por modelo
    mini-lcm sinteticas gerar --simular    # buscas sintéticas para o fine-tuning: ver o pedido
    mini-lcm sinteticas gerar              # uma chamada por produto (retoma de onde parou); depois: montar
    mini-lcm treinar --epocas 2 --lote 64   # fine-tuning na GPU local; depois GEMMA_MODELO=dados/modelos/gemma-ajustado
    mini-lcm varredura treinos/noite.yaml --conferir   # vários treinos sem supervisão (scripts/noite.sh)
    mini-lcm custos
    mini-lcm status

    Variantes de embedding (no .env ou na frente do comando):
    TEXTO_ITEM=titulo mini-lcm indexar --canal texto
    EMBEDDER=clip+e5 mini-lcm indexar --canal texto

Cada módulo desta pasta é um grupo de comandos. Ele declara os seus argumentos em `registrar` e
associa cada comando a uma função; `main` só monta o parser e chama a função escolhida.
"""

from __future__ import annotations

import argparse
import logging

from ..armazenamento import Armazenamento, ArmazenamentoLocal, ArmazenamentoPostgres
from ..config import Config, carregar_config
from . import avaliacao, busca, catalogo, recomendacao, treino

GRUPOS = (catalogo, busca, avaliacao, recomendacao, treino)


def abrir_armazenamento(cfg: Config) -> Armazenamento:
    if cfg.database_url:
        return ArmazenamentoPostgres(cfg.database_url, categorias=[(c.slug, c.nome) for c in cfg.categorias])
    return ArmazenamentoLocal(cfg.pasta_dados)


def criar_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="mini-lcm", description="Motor de personalização em miniatura")
    p.add_argument("-v", "--verboso", action="store_true")
    sub = p.add_subparsers(dest="comando", required=True)
    for grupo in GRUPOS:
        grupo.registrar(sub)
    return p


def main(argv: list[str] | None = None) -> None:
    args = criar_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verboso else logging.WARNING, format="%(levelname)s %(message)s")
    if getattr(args, "sem_armazenamento", False):  # não precisa de catálogo nem de banco
        args.func(None, None, args)
        return
    cfg = carregar_config()
    arm = abrir_armazenamento(cfg)
    try:
        args.func(cfg, arm, args)
    finally:
        arm.fechar()
