"""O que mais de um grupo de comandos usa."""

from __future__ import annotations

import argparse

from ..modelos import Filtros


def filtros(args) -> Filtros:
    return Filtros(categoria=args.categoria, preco_min=args.preco_min, preco_max=args.preco_max, condicao=args.condicao)



def args_filtros(p: argparse.ArgumentParser) -> None:
    p.add_argument("--categoria")
    p.add_argument("--preco-min", type=float)
    p.add_argument("--preco-max", type=float)
    p.add_argument("--condicao", choices=["novo", "usado"])
