"""Comandos do catálogo: importar produtos, gerar vetores, migrar e ver custos."""

from __future__ import annotations

import json
import sys

from ..amazon import importar_avaliacoes, importar_itens, importar_por_usuarios, inspecionar
from ..armazenamento import Armazenamento, ArmazenamentoLocal
from ..config import Config
from ..custo import RegistroCusto, cronometro, resumir
from ..embeddings import criar_embedder
from ..indexacao import gerar_embeddings


def _chave_sem_carregar(cfg: Config, canal: str) -> str:
    """A chave de vetores do EMBEDDER atual, sem carregar os modelos (que levam minutos)."""
    from ..embeddings import ClipComE5, ClipComGemma2, ClipLocal, EmbeddingGemma2, EmbedderFalso

    modo = cfg.texto_item
    if cfg.embedder == "fake":
        return EmbedderFalso(texto_item=modo).chave(canal)
    if canal == "imagem":
        return EmbeddingGemma2.NOME_G if cfg.embedder == "gemma2" else ClipLocal.NOME_CLIP
    if cfg.embedder == "clip":
        return ClipLocal.NOME_CLIP if modo == "completo" else f"{ClipLocal.NOME_CLIP}@{modo}"
    if cfg.embedder == "clip+e5":
        return f"{ClipComE5.NOME_TEXTO}@{modo}"
    if cfg.embedder == "clip+gemma2":
        return f"{ClipComGemma2.NOME_TEXTO}@{modo}"
    return f"{EmbeddingGemma2.NOME_G}@{modo}"



def cmd_inspecionar(cfg: Config, arm: Armazenamento, args) -> None:
    info = inspecionar(cfg.pasta_brutos, args.fonte, amostra=args.amostra)
    print(f"{info['produtos_lidos']} produtos lidos: {info['com_foto']} com foto, {info['com_preco']} com preço\n")
    print("Categorias mais comuns (use os nomes em categorias_contem):")
    for nome, n in info["categorias_mais_comuns"]:
        print(f"  {n:7}  {nome}")



def cmd_importar(cfg: Config, arm: Armazenamento, args) -> None:
    """Importa uma categoria e SUBSTITUI o catálogo e as avaliações dela pelo resultado.

    Produtos que saem levam junto vetores e avaliações; os que continuam mantêm os vetores
    (o `indexar` seguinte só processa os novos), mas as avaliações deles são trocadas pelas
    da importação atual. Rodar a mesma importação duas vezes dá sempre o mesmo resultado.
    """
    categorias = [cfg.categoria(args.categoria)] if args.categoria else cfg.categorias
    for cat in categorias:
        reg = RegistroCusto(etapa="importacao", modelo=f"amazon:{cat.fonte_amazon}")
        with cronometro(reg):
            if cat.selecao == "usuarios":
                print(f"{cat.slug}: selecionando usuários com >= {cat.min_avaliacoes_usuario} avaliações "
                      "(duas passadas pelo arquivo de avaliações; pode levar vários minutos)...")
                itens, avaliacoes, contagem = importar_por_usuarios(cat, cfg.pasta_brutos)
            else:
                itens, contagem = importar_itens(cat, cfg.pasta_brutos)
                avaliacoes = [] if args.sem_avaliacoes else list(
                    importar_avaliacoes(cat, cfg.pasta_brutos, {i.id for i in itens}))
            novos_ids = {i.id for i in itens}
            saem = sorted(arm.ids_categoria(cat.slug) - novos_ids)
            arm.remover_itens(saem)
            # As avaliações da categoria também são substituídas: sem isto, produtos que continuam
            # no catálogo manteriam avaliações de importações anteriores (feitas com outra regra de
            # seleção), e o resultado dependeria do histórico de importações.
            arm.remover_avaliacoes_dos_itens(sorted(novos_ids))
            novos = arm.salvar_itens(itens)
            for inicio in range(0, len(avaliacoes), 50_000):
                arm.salvar_avaliacoes(avaliacoes[inicio : inicio + 50_000])
            reg.itens = len(itens)
        arm.registrar_custo(reg)
        print(f"{cat.slug}: {len(itens)} produtos ({novos} novos, {len(saem)} removidos), "
              f"{len(avaliacoes)} avaliações")
        print(f"  detalhes: {json.dumps(contagem, ensure_ascii=False)}")



def cmd_indexar(cfg: Config, arm: Armazenamento, args) -> None:
    embedder = criar_embedder(cfg.embedder, cfg.texto_item)
    canais = (args.canal,) if args.canal else ("texto", "imagem")
    for canal, reg in gerar_embeddings(arm, embedder, canais, args.categoria).items():
        print(f"{canal}: {reg.itens} itens em {reg.segundos:.1f}s ({reg.falhas} fotos com falha)")



def cmd_migrar_para_postgres(cfg: Config, arm: Armazenamento, args) -> None:
    from ..migracao import migrar

    if not cfg.database_url:
        sys.exit("Preencha DATABASE_URL no .env (a URL do Supabase) antes de migrar.")
    origem = ArmazenamentoLocal(cfg.pasta_dados)
    if not origem.itens:
        sys.exit(f"Nada para migrar: {cfg.pasta_dados} não tem produtos.")
    chaves = None
    if not args.todos:
        chaves = {(_chave_sem_carregar(cfg, canal), canal) for canal in ("texto", "imagem")}
    print(f"Copiando de {cfg.pasta_dados} para o Postgres"
          + ("" if chaves is None else f" (vetores: {', '.join(sorted(m for m, _ in chaves))})") + "...")
    resumo = migrar(origem, arm, chaves)
    print(f"\nPronto: {resumo['itens']} produtos, {resumo['avaliacoes']} avaliações, "
          f"{sum(resumo['vetores'].values())} vetores e {resumo['custos']} registros de custo.")



def cmd_custos(cfg: Config, arm: Armazenamento, args) -> None:
    linhas = resumir(arm.custos())
    if not linhas:
        print("Nenhum custo registrado ainda.")
        return
    print("| Etapa | Modelo | Itens | Falhas | Segundos | ms/item | US$ | US$/1000 itens |")
    print("|---|---|---|---|---|---|---|---|")
    for l in linhas:
        print(f"| {l['etapa']} | {l['modelo']} | {l['itens']} | {l['falhas']} | {l['segundos']} | "
              f"{l['ms_por_item']} | {l['custo_usd']} | {l['usd_por_1000_itens']} |")



def cmd_status(cfg: Config, arm: Armazenamento, args) -> None:
    print(json.dumps(arm.estatisticas(), indent=2, ensure_ascii=False))


def registrar(sub) -> None:
    """Declara os comandos deste grupo e a função que executa cada um."""
    s = sub.add_parser("inspecionar", help="mostra as categorias de um domínio da Amazon")
    s.add_argument("fonte", help="ex.: Toys_and_Games")
    s.add_argument("--amostra", type=int, default=50_000)
    s.set_defaults(func=cmd_inspecionar)

    s = sub.add_parser("importar", help="importa produtos e avaliações dos arquivos da Amazon")
    s.add_argument("--categoria")
    s.add_argument("--sem-avaliacoes", action="store_true", help="só produtos (só na seleção por produtos)")
    s.set_defaults(func=cmd_importar)

    s = sub.add_parser("indexar", help="gera os embeddings que faltam")
    s.add_argument("--categoria")
    s.add_argument("--canal", choices=["texto", "imagem"])
    s.set_defaults(func=cmd_indexar)

    s = sub.add_parser("migrar-para-postgres", help="copia dados/ (produtos, avaliações, vetores) para o Postgres")
    s.add_argument("--todos", action="store_true", help="copia os vetores de todas as variantes, não só as em uso")
    s.set_defaults(func=cmd_migrar_para_postgres)

    sub.add_parser("custos", help="tempo e custo por etapa").set_defaults(func=cmd_custos)

    sub.add_parser("status", help="quantos itens e vetores existem").set_defaults(func=cmd_status)
