"""Comandos do fine-tuning: buscas sintéticas, treino e varredura."""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

from ..armazenamento import Armazenamento
from ..config import Config
from ..embeddings import criar_embedder


def cmd_sinteticas(cfg: Config, arm: Armazenamento, args) -> None:
    from collections import Counter

    from .. import sinteticas as s

    pasta = cfg.pasta_dados / "sinteticas"
    pasta.mkdir(parents=True, exist_ok=True)
    estado_arq, respostas_arq = pasta / "lote.json", pasta / "respostas.json"
    itens = arm.obter_itens(sorted(i for c in cfg.categorias for i in arm.ids_categoria(c.slug)))

    if args.acao in ("gerar", "enviar"):
        escolhidos = s.escolher_produtos(list(itens.values()), args.por_categoria, args.semente)
        exemplo = pasta / "pedido-exemplo.txt"
        exemplo.write_text("\n\n========\n\n".join(s.prompt_do_produto(i) for i in escolhidos[:3]), encoding="utf-8")
        geracoes = Counter(s.geracao_monster_high(i) for i in escolhidos)
        geracoes.pop(None, None)
        print(f"{len(escolhidos)} produtos ({dict(Counter(i.categoria for i in escolhidos))}). "
              f"Monster High com geração: {dict(geracoes)}. Três prompts de exemplo em {exemplo}")
        if args.simular:
            print("Simulação: nada enviado.")
            return
        info = {"modelo": cfg.juiz.modelo, "ids": [i.id for i in escolhidos], "semente": args.semente}
        if args.acao == "gerar":  # chamada direta, funciona no plano gratuito
            ja = json.loads(respostas_arq.read_text(encoding="utf-8")) if respostas_arq.exists() else {}
            estado_arq.write_text(json.dumps(info, ensure_ascii=False), encoding="utf-8")

            def salvar(r):
                respostas_arq.write_text(json.dumps(r, ensure_ascii=False), encoding="utf-8")

            if args.motor == "ollama":
                resps = s.gerar_direto(escolhidos, ja, "", args.modelo_local, pausa_s=0, salvar=salvar,
                                       motor="ollama", url_ollama=args.url_ollama)
            else:
                resps = s.gerar_direto(escolhidos, ja, cfg.juiz.api_key, cfg.juiz.modelo, pausa_s=args.pausa,
                                       salvar=salvar)
            faltam = len(escolhidos) - sum(i.id in resps for i in escolhidos)
            print(f"Respostas: {len(resps)}. " + ("Rode de novo para continuar." if faltam else
                                                 "Completo. Agora: mini-lcm sinteticas montar"))
            return
        corpo = s.corpo_do_lote(escolhidos)
        print(f"Pedido de {len(json.dumps(corpo).encode()) / 1e6:.1f} MB (limite 20 MB).")
        cliente = s.ClienteLote(cfg.juiz.api_key, cfg.juiz.modelo)
        info["nome"] = cliente.enviar(corpo)
        estado_arq.write_text(json.dumps(info, ensure_ascii=False), encoding="utf-8")
        print(f"Lote enviado: {info['nome']}. Acompanhe com: mini-lcm sinteticas status")
        return

    if not estado_arq.exists():
        sys.exit("Nada gerado ainda. Rode: mini-lcm sinteticas gerar")
    info = json.loads(estado_arq.read_text(encoding="utf-8"))

    if args.acao in ("status", "baixar"):
        if "nome" not in info:
            sys.exit("O último envio foi direto (gerar), não por lote: rode mini-lcm sinteticas montar")
        cliente = s.ClienteLote(cfg.juiz.api_key, info["modelo"])
        lote = s.esperar(cliente, info["nome"]) if args.esperar else cliente.consultar(info["nome"])
        estado = s.estado(lote)
        print(f"{info['nome']}: {estado}")
        if args.acao == "status" or not estado.endswith("SUCCEEDED"):
            return
        respostas_arq.write_text(json.dumps(s.respostas(lote), ensure_ascii=False), encoding="utf-8")
        tok_in, tok_out = s.uso_de_tokens(lote)
        print(f"Tokens: {tok_in} de entrada, {tok_out} de saída")

    # montar: respostas -> pares filtrados e separados
    from ..rotulagem_html import carregar_lote

    resps = json.loads(respostas_arq.read_text(encoding="utf-8")) if respostas_arq.exists() else {}
    resps = {k: v for k, v in resps.items() if k in set(info["ids"])}
    pares = s.montar_pares(resps, itens, semente=info["semente"], texto_item=cfg.texto_item)
    removidos = []
    if not args.sem_filtro:
        gabarito = [c["texto"] for lote_yaml in ("consultas-escolha", "consultas-conferencia")
                    for c in carregar_lote(cfg.pasta_avaliacao / f"{lote_yaml}.yaml")]
        embedder = criar_embedder(cfg.embedder, cfg.texto_item)
        pares, removidos = s.remover_vazamento(pares, gabarito, embedder, args.limiar)
    s.salvar_pares(pares, pasta / "pares.jsonl")

    print(f"Respostas: {len(resps)} de {len(info['ids'])} produtos")
    print(f"Pares: {len(pares)} · por conjunto: {dict(Counter(p.conjunto for p in pares))}")
    print(f"Por tipo: {dict(Counter(p.tipo for p in pares))} · por categoria: {dict(Counter(p.categoria for p in pares))}")
    print(f"Com geração de Monster High: {dict(Counter(p.geracao for p in pares if p.geracao))}")
    print(f"Removidos por parecerem com o gabarito (cosseno >= {args.limiar}): {len(removidos)}")
    for busca, consulta, sim in removidos[:10]:
        print(f"  {sim:.2f}  \"{busca}\"  ~  \"{consulta}\"")
    print("Amostra:")
    for p in random.Random(0).sample(pares, min(8, len(pares))):
        print(f"  [{p.tipo}] {p.consulta}  →  {itens[p.item_id].titulo[:70]}")
    print(f"Arquivo para o treino: {pasta / 'pares.jsonl'}")



def cmd_treinar(cfg: Config, arm: Armazenamento, args) -> None:
    from ..treino import treinar

    pares = Path(args.pares) if args.pares else cfg.pasta_dados / "sinteticas" / "pares.jsonl"
    if not pares.exists():
        sys.exit(f"Arquivo de pares não encontrado: {pares}. Rode antes: mini-lcm sinteticas montar")
    saida = Path(args.saida) if args.saida else cfg.pasta_dados / "modelos" / "gemma-ajustado"
    treinar(pares, saida, epocas=args.epocas, taxa=args.taxa, lote=args.lote, semente=args.semente,
            registro=args.registro, perda_nome=args.perda, mini_lote=args.mini_lote,
            negativos_dificeis=args.negativos_dificeis, salvar_modelo=not args.sem_salvar)



def cmd_varredura(cfg: Config, arm: Armazenamento, args) -> None:
    from datetime import date

    from .. import varredura as v

    config = Path(args.config)
    pares = Path(args.pares) if args.pares else cfg.pasta_dados / "sinteticas" / "pares.jsonl"
    pasta = Path(args.pasta) if args.pasta else cfg.pasta_dados / "varredura"
    treinos = v.carregar_config(config)
    if args.conferir:
        problemas = v.conferir(treinos, pares, pasta)
        print("Pronto para começar." if not problemas else "Problemas:\n- " + "\n- ".join(problemas))
        return
    linhas = v.resultados(treinos, pasta) if args.relatorio else v.rodar(config, pares, pasta)
    texto = v.relatorio(linhas, config.stem)
    destino = cfg.pasta_avaliacao / "resultados" / f"varredura-{config.stem}-{date.today():%Y%m%d}.md"
    destino.parent.mkdir(parents=True, exist_ok=True)
    destino.write_text(texto, encoding="utf-8")
    print(f"\n{texto}\nRelatório salvo em {destino}")


def registrar(sub) -> None:
    """Declara os comandos deste grupo e a função que executa cada um."""
    s = sub.add_parser("sinteticas", help="buscas sintéticas para o fine-tuning (Gemini)")
    s.add_argument("acao", choices=["gerar", "montar", "enviar", "status", "baixar"],
                   help="gerar: chamada direta (plano gratuito); montar: pares a partir das respostas; "
                        "enviar/status/baixar: API de lotes (exige faturamento ativo)")
    s.add_argument("--pausa", type=float, default=4.0, help="segundos entre chamadas no gerar (Gemini)")
    s.add_argument("--motor", choices=["gemini", "ollama"], default="gemini",
                   help="gerar com o Gemini (API) ou com um modelo aberto local pelo Ollama (GPU, sem limite diário)")
    s.add_argument("--modelo-local", default="gemma3:12b", help="modelo do Ollama (motor ollama)")
    s.add_argument("--url-ollama", default="http://localhost:11434")
    s.add_argument("--por-categoria", type=int, default=2000, help="produtos sorteados por categoria (enviar)")
    s.add_argument("--semente", type=int, default=0)
    s.add_argument("--simular", action="store_true", help="monta o pedido e mostra exemplos, sem enviar")
    s.add_argument("--esperar", action="store_true", help="consulta a cada minuto até o lote terminar")
    s.add_argument("--sem-filtro", action="store_true", help="não remove buscas parecidas com o gabarito")
    s.add_argument("--limiar", type=float, default=0.85, help="similaridade a partir da qual a busca é removida")
    s.set_defaults(func=cmd_sinteticas)

    s = sub.add_parser("treinar", help="fine-tuning do EmbeddingGemma 2 com as buscas sintéticas (GPU)")
    s.add_argument("--pares", help="padrão: dados/sinteticas/pares.jsonl")
    s.add_argument("--saida", help="pasta do modelo ajustado (padrão: dados/modelos/gemma-ajustado)")
    s.add_argument("--epocas", type=int, default=2)
    s.add_argument("--taxa", type=float, default=2e-5, help="taxa de aprendizado")
    s.add_argument("--lote", type=int, default=64, help="pares por lote (mais = mais negativos; limite: memória da GPU)")
    s.add_argument("--semente", type=int, default=0)
    s.add_argument("--registro", choices=["none", "tensorboard", "mlflow"], default="none",
                   help="registro de experimentos (tensorboard: curvas; mlflow: comparar treinos)")
    s.add_argument("--perda", choices=["mnrl", "cached"], default="mnrl",
                   help="cached: lote grande em pedaços (mais negativos com pouca memória de GPU)")
    s.add_argument("--mini-lote", type=int, default=16, help="tamanho dos pedaços da perda cached")
    s.add_argument("--negativos-dificeis", action="store_true", help="um produto errado parecido por busca")
    s.add_argument("--sem-salvar", action="store_true", help="só métricas, sem salvar o modelo (varredura)")
    s.set_defaults(func=cmd_treinar, sem_armazenamento=False)

    s = sub.add_parser("varredura", help="vários treinos em sequência, sem supervisão (ex.: à noite)")
    s.add_argument("config", help="arquivo de treinos, ex.: treinos/noite.yaml")
    s.add_argument("--pares", help="padrão: dados/sinteticas/pares.jsonl")
    s.add_argument("--pasta", help="padrão: dados/varredura")
    s.add_argument("--conferir", action="store_true", help="só confere GPU, disco e tempo estimado")
    s.add_argument("--relatorio", action="store_true", help="só refaz o relatório com o que já rodou")
    s.set_defaults(func=cmd_varredura)
