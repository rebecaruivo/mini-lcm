"""Comandos de busca: consulta em linguagem natural e sondagem rápida sem rótulos."""

from __future__ import annotations

import sys
from pathlib import Path

from ..armazenamento import Armazenamento
from ..busca import MODOS, ConfigBusca, buscar
from ..config import Config, ParametrosRecomendacao
from ..custo import RegistroCusto
from ..embeddings import criar_embedder
from ..perfil import perfis_do_usuario
from ..sondagem import sondagem_markdown, sondar
from .comum import args_filtros, filtros


def _meia_vida_comum(cfg: Config) -> float | None:
    """A busca personalizada monta perfis de todas as categorias do usuário de uma vez;
    usa a meia-vida da primeira categoria (hoje todas usam o mesmo valor)."""
    return cfg.categorias[0].recomendacao.meia_vida if cfg.categorias else ParametrosRecomendacao().meia_vida



def cmd_buscar(cfg: Config, arm: Armazenamento, args) -> None:
    embedder = criar_embedder(cfg.embedder, cfg.texto_item)
    reg = RegistroCusto(etapa="busca", modelo=embedder.nome)
    peso = args.peso_imagem
    if peso is None:  # o peso escolhido para a categoria, ou 0,5 sem categoria
        peso = next((c.peso_imagem for c in cfg.categorias if c.slug == args.categoria), 0.5)
    config = ConfigBusca(modo=args.modo, peso_imagem=peso)
    perfis = None
    if args.usuario:
        perfis = perfis_do_usuario(arm, embedder, args.usuario, meia_vida=_meia_vida_comum(cfg))
        if not perfis:
            sys.exit(f"Usuário {args.usuario} sem histórico. Veja usuários com `mini-lcm usuarios --categoria ...`.")
        print(f"Personalizado para {args.usuario} (categorias com perfil: {', '.join(sorted(perfis))}; "
              f"peso do perfil: {args.peso_perfil})\n")
    resultados = buscar(arm, embedder, args.consulta, filtros(args), k=args.k, config=config, registro=reg,
                        perfis=perfis, peso_perfil=args.peso_perfil)
    arm.registrar_custo(reg)
    if not resultados:
        print("Nenhum resultado. Rodou `mini-lcm indexar`? Os filtros estão muito restritos?")
    for n, r in enumerate(resultados, start=1):
        it = r.item
        canais = "  ".join(f"{c}: #{r.posicoes[c]} (sim {r.similaridades[c]:.2f})" for c in r.posicoes)
        print(f"{n:2}. {it.titulo}\n    {it.preco_formatado} · {it.condicao} · {it.categoria} · {it.link}\n    {canais}")
    print(f"\n{reg.segundos * 1000:.0f} ms")



def cmd_sondar(cfg: Config, arm: Armazenamento, args) -> None:
    embedder = criar_embedder(cfg.embedder, cfg.texto_item)
    pendentes = arm.itens_sem_embedding(embedder.chave("texto"), "texto", args.categoria)
    if pendentes:
        sys.exit(f"{len(pendentes)} produtos ainda sem vetor de texto para esta variante "
                 f"({embedder.chave('texto')}). Rode `mini-lcm indexar --canal texto` antes.")
    linhas = sondar(arm, embedder, args.termos, filtros(args), k=args.k)
    texto = sondagem_markdown(linhas, embedder.nome, args.k)
    print(texto)
    if args.salvar:
        Path(args.salvar).parent.mkdir(parents=True, exist_ok=True)
        with open(args.salvar, "a", encoding="utf-8") as f:
            tabela = texto.split("\n", 2)[2]  # sem a linha "Variante:", que vira o título
            f.write(f"#### {args.categoria or 'todas as categorias'} · {embedder.nome}\n\n{tabela}\n\n")
        print(f"\nAcrescentado a {args.salvar}")


def registrar(sub) -> None:
    """Declara os comandos deste grupo e a função que executa cada um."""
    s = sub.add_parser("buscar", help="busca em linguagem natural com filtros")
    s.add_argument("consulta")
    args_filtros(s)
    s.add_argument("--modo", choices=MODOS, default="fusao")
    s.add_argument("--peso-imagem", type=float, help="na fusão: 0 = só texto, 1 = só imagem (padrão: o da categoria)")
    s.add_argument("--usuario", help="personaliza a ordem pelo histórico deste usuário")
    s.add_argument("--peso-perfil", type=float, default=0.5, help="quanto o gosto pesa contra a consulta (0 = sem)")
    s.add_argument("-k", type=int, default=10)
    s.set_defaults(func=cmd_buscar)

    s = sub.add_parser("sondar", help="teste rápido sem rótulos: buscar nomes e ver se eles aparecem no topo")
    s.add_argument("termos", nargs="+", help='ex.: "monster high" barbie troll')
    args_filtros(s)
    s.add_argument("-k", type=int, default=10)
    s.add_argument("--salvar", help="acrescenta a tabela a um .md (para comparar variantes)")
    s.set_defaults(func=cmd_sondar)
