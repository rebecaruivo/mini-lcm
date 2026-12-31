"""Comandos da fase 2: perfil de gosto, recomendação e avaliação temporal."""

from __future__ import annotations

import sys
from pathlib import Path

from ..armazenamento import Armazenamento
from ..avaliacao_recomendacao import avaliar_recomendacao, relatorio_recomendacao_markdown
from ..config import Config, ParametrosRecomendacao
from ..embeddings import criar_embedder
from ..recomendacao import Catalogo, Recomendador, explicar
from ..recomendacao import METODOS as METODOS_REC


def _titulo(arm: Armazenamento, item_id: str) -> str:
    item = arm.obter_itens([item_id]).get(item_id)
    return item.titulo[:90] if item else item_id



def _parametros(cfg: Config, slug: str) -> ParametrosRecomendacao:
    """Parâmetros de recomendação da categoria; os padrões, se ela não estiver em categorias.yaml."""
    return next((c.recomendacao for c in cfg.categorias if c.slug == slug), ParametrosRecomendacao())



def cmd_usuarios(cfg: Config, arm: Armazenamento, args) -> None:
    avaliacoes = arm.avaliacoes_de(categoria=args.categoria)
    por_usuario: dict[str, list] = {}
    for a in avaliacoes:
        por_usuario.setdefault(a.usuario, []).append(a)
    ordenados = sorted(por_usuario.items(), key=lambda kv: (-len(kv[1]), kv[0]))
    com_5 = sum(1 for _, avs in ordenados if len(avs) >= 5)
    print(f"{len(ordenados)} usuários, {com_5} com 5 ou mais avaliações em '{args.categoria}'. Os {args.n} com mais:\n")
    for usuario, avs in ordenados[: args.n]:
        media = sum(a.nota for a in avs) / len(avs)
        print(f"  {usuario}  {len(avs):3} avaliações · nota média {media:.1f} · {avs[0].momento[:10]} a {avs[-1].momento[:10]}")



def cmd_perfil(cfg: Config, arm: Armazenamento, args) -> None:
    embedder = criar_embedder(cfg.embedder, cfg.texto_item)
    historico = arm.avaliacoes_de(categoria=args.categoria, usuario=args.usuario)
    if not historico:
        sys.exit(f"Usuário {args.usuario} sem avaliações em '{args.categoria}'.")
    print(f"Histórico de {args.usuario} em '{args.categoria}' ({len(historico)} avaliações):\n")
    for a in historico:
        print(f"  {a.momento[:10]}  nota {a.nota:.0f}  {_titulo(arm, a.item_id)}")
    catalogo = Catalogo.carregar(arm, embedder, args.categoria)
    par = _parametros(cfg, args.categoria)
    rec = Recomendador(catalogo, par.meia_vida, par.janela_dias, par.peso_em_alta, par.vagas_novos).ajustar(
        arm.avaliacoes_de(categoria=args.categoria))
    print(f"\nRecomendados ({args.metodo}):\n")
    for n, (item_id, _) in enumerate(rec.recomendar(args.metodo, historico, k=args.k), start=1):
        motivo = explicar(catalogo, item_id, historico)
        porque = f"\n      parecido com: {_titulo(arm, motivo)}" if motivo else ""
        print(f"  {n:2}. {_titulo(arm, item_id)}{porque}")



def cmd_avaliar_recomendacao(cfg: Config, arm: Armazenamento, args) -> None:
    embedder = criar_embedder(cfg.embedder, cfg.texto_item)
    catalogo = Catalogo.carregar(arm, embedder, args.categoria)
    metodos = tuple(m.strip() for m in args.metodos.split(","))
    historicos = (1, 2, 3, 5, None) if args.curva else (None,)
    par = _parametros(cfg, args.categoria)  # valores escolhidos no conjunto de escolha; as opções sobrepõem
    meia_vida = None if args.sem_recencia else (args.meia_vida if args.meia_vida is not None else par.meia_vida)
    rel = avaliar_recomendacao(catalogo, arm.avaliacoes_de(categoria=args.categoria), metodos, k=args.k,
                               min_historico=args.min_historico, historicos=historicos,
                               meia_vida=meia_vida, escolha=args.escolha, corte=args.corte,
                               janela_dias=args.janela_dias or par.janela_dias,
                               peso_em_alta=args.peso_em_alta if args.peso_em_alta is not None else par.peso_em_alta,
                               vagas_novos=args.vagas_novos if args.vagas_novos is not None else par.vagas_novos)
    texto = relatorio_recomendacao_markdown(rel, args.categoria, embedder.nome)
    print(texto)
    if args.salvar:
        Path(args.salvar).parent.mkdir(parents=True, exist_ok=True)
        with open(args.salvar, "a", encoding="utf-8") as f:
            conjunto = f" · corte por {args.corte}" + (" · conjunto de escolha" if args.escolha else " · conferência")
            f.write(f"## Recomendação · {args.categoria}{conjunto}\n\n{texto}\n\n")
        print(f"\nAcrescentado a {args.salvar}")


def registrar(sub) -> None:
    """Declara os comandos deste grupo e a função que executa cada um."""
    s = sub.add_parser("usuarios", help="fase 2: usuários com mais avaliações numa categoria")
    s.add_argument("--categoria", required=True)
    s.add_argument("-n", type=int, default=15)
    s.set_defaults(func=cmd_usuarios)

    s = sub.add_parser("perfil", help="fase 2: histórico de um usuário e o que o sistema recomenda, com o motivo")
    s.add_argument("usuario")
    s.add_argument("--categoria", required=True)
    s.add_argument("--metodo", choices=METODOS_REC, default="hibrido")
    s.add_argument("-k", type=int, default=10)
    s.set_defaults(func=cmd_perfil)

    s = sub.add_parser("avaliar-recomendacao", help="fase 2: adivinha a última avaliação de cada pessoa (sem rótulos)")
    s.add_argument("--categoria", required=True)
    s.add_argument("--metodos", default=",".join(METODOS_REC))
    s.add_argument("-k", type=int, default=10)
    s.add_argument("--min-historico", type=int, default=3)
    s.add_argument("--curva", action="store_true", help="também mede com só 1, 2, 3 e 5 avaliações de histórico")
    s.add_argument("--corte", choices=["data", "usuario"], default="data",
                   help="data: cortes semestrais globais, sem vazamento (padrão); usuario: última avaliação de cada pessoa")
    s.add_argument("--meia-vida", type=float, help="decaimento pela recência, em avaliações (padrão: categorias.yaml)")
    s.add_argument("--janela-dias", type=int, help="janela do método em_alta (padrão: categorias.yaml)")
    s.add_argument("--peso-em-alta", type=float, help="peso da lista em_alta no hibrido_alta (padrão: categorias.yaml)")
    s.add_argument("--vagas-novos", type=int,
                   help="posições do top 10 do hibrido_alta reservadas para produtos novos (padrão: categorias.yaml)")
    s.add_argument("--sem-recencia", action="store_true", help="média simples, sem decaimento (linha de base)")
    s.add_argument("--escolha", "--validacao", dest="escolha", action="store_true",
                   help="avalia no conjunto de escolha (cortes mais antigos; no corte por usuário, a penúltima "
                        "avaliação), para escolher parâmetros sem tocar na conferência")
    s.add_argument("--salvar", help="acrescenta o relatório a um .md")
    s.set_defaults(func=cmd_avaliar_recomendacao)
