"""Comandos de avaliação: rotular, julgar com IA, medir concordância e comparar modos de busca."""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

from ..armazenamento import Armazenamento
from ..avaliacao import (
    ConsultaRotulada,
    avaliar,
    carregar_gabarito,
    comparacao_pareada,
    obter_ou_criar,
    pool_para_rotular,
    relatorio_markdown,
    rotular,
    salvar_gabarito,
)
from ..busca import MODOS
from ..calibracao import (
    amostra_auditoria,
    amostra_calibracao,
    auditar,
    concordancia,
    julgar_pendentes,
    relatorio_concordancia_texto,
    revisar,
)
from ..config import Config
from ..embeddings import criar_embedder
from ..juiz import JuizGemini, carregar_rubrica, hash_rubrica
from ..modelos import Filtros
from ..rotulagem_html import carregar_lote, gerar_pagina, importar_notas
from .comum import args_filtros, filtros


def _filtros_dict(args) -> dict:
    return {k: v for k, v in vars(filtros(args)).items() if v is not None}



def _itens_do_gabarito(arm: Armazenamento, gabarito) -> dict:
    ids = {i for c in gabarito for i in list(c.notas_humanas) + list(c.notas_ia)}
    return arm.obter_itens(sorted(ids))



def _rotular_em_pagina(cfg: Config, arm: Armazenamento, embedder, gabarito, args) -> None:
    if args.amostra:
        return _rotular_amostra(cfg, arm, gabarito, args)
    lote = []
    for c in carregar_lote(Path(args.lote)):
        consulta = next((g for g in gabarito if g.texto == c["texto"] and g.filtros == c["filtros"]), None)
        consulta = consulta or ConsultaRotulada(id="", texto=c["texto"], filtros=c["filtros"], perfil=c["perfil"])
        itens = pool_para_rotular(arm, embedder, consulta.texto, Filtros(**c["filtros"]), args.profundidade,
                                  semente=0)
        pendentes = [i for i in itens if i.id not in consulta.notas_humanas]
        lote.append((consulta, c["tipo"], pendentes))
        print(f'"{c["texto"]}": {len(itens)} produtos no pool, {len(pendentes)} sem nota sua')
    Path(args.html).parent.mkdir(parents=True, exist_ok=True)
    Path(args.html).write_text(gerar_pagina(lote, cfg.rubrica.read_text(encoding="utf-8")), encoding="utf-8")
    print(f"\nPágina gravada em {args.html} ({sum(len(i) for _, _, i in lote)} produtos). Abra no navegador, "
          f"dê as notas e use 'Baixar notas'; depois: mini-lcm importar-notas <arquivo baixado>")



def _consultas_do_lote(gabarito, caminho: Path) -> list[tuple[ConsultaRotulada, str]]:
    """As consultas do YAML, criadas no gabarito se ainda não existirem."""
    return [(obter_ou_criar(gabarito, c["texto"], c["filtros"], c["perfil"]), c["tipo"]) for c in carregar_lote(caminho)]



def _rotular_amostra(cfg: Config, arm: Armazenamento, gabarito, args) -> None:
    consultas = _consultas_do_lote(gabarito, Path(args.lote))
    julgadas = [c for c, _ in consultas if c.notas_ia]
    if not julgadas:
        sys.exit("Nenhuma consulta do lote foi julgada pela IA ainda. Rode antes:\n"
                 f"  mini-lcm julgar --lote {args.lote} --profundidade {args.profundidade}")
    metade = 0 if args.sem_auditoria else args.amostra // 2
    amostra = amostra_calibracao(julgadas, aleatoria=args.amostra - metade, estratificada=metade)
    itens = arm.obter_itens(sorted({i for _, i, _ in amostra}))
    lote = []
    for c, tipo in consultas:
        escolhidos = [(i, aud) for cid, i, aud in amostra if cid == c.id and i in itens]
        if escolhidos:
            random.Random(c.id).shuffle(escolhidos)
            lote.append((c, tipo, [itens[i] for i, _ in escolhidos], {i for i, aud in escolhidos if aud}))
    salvar_gabarito(cfg.gabarito, gabarito)
    Path(args.html).parent.mkdir(parents=True, exist_ok=True)
    Path(args.html).write_text(gerar_pagina(lote, cfg.rubrica.read_text(encoding="utf-8")), encoding="utf-8")
    n_aud = sum(1 for *_, aud in amostra if aud)
    print(f"Página gravada em {args.html}: {len(amostra)} produtos de {len(lote)} consultas "
          f"({len(amostra) - n_aud} sorteados ao acaso para a calibração, {n_aud} estratificados para a auditoria). "
          f"Abra no navegador, dê as notas e use 'Baixar notas'; depois: mini-lcm importar-notas <arquivo baixado>")



def _juiz(cfg: Config) -> JuizGemini:
    j = cfg.juiz
    return JuizGemini(j.api_key, carregar_rubrica(cfg.rubrica), j.modelo, j.preco_entrada_1m, j.preco_saida_1m)



def _so_do_lote(gabarito: list[ConsultaRotulada], caminho: str | None) -> list[ConsultaRotulada]:
    if not caminho:
        return gabarito
    chaves = {(c["texto"], json.dumps(c["filtros"], sort_keys=True)) for c in carregar_lote(Path(caminho))}
    return [c for c in gabarito if (c.texto, json.dumps(c.filtros, sort_keys=True)) in chaves]



def _grade_de_pesos(arm: Armazenamento, embedder, gabarito: list[ConsultaRotulada], args) -> None:
    """NDCG@k, recall@k e MRR da fusão para cada peso da imagem, separado por categoria."""
    pesos = [float(p) for p in args.pesos.split(",")]
    comparar = [float(p) for p in args.comparar.split(",")] if getattr(args, "comparar", None) else None
    if comparar and (len(comparar) != 2 or any(p not in pesos for p in comparar)):
        sys.exit("--comparar recebe dois pesos que também estejam em --pesos, ex.: --pesos 0,0.7,1 --comparar 0.7,1")
    k = args.k
    secoes_comparacao = []
    categorias = sorted({c.filtros.get("categoria", "") for c in gabarito})
    linhas = [f"Grade do peso da imagem na fusão · notas: {args.fonte}" + (f" · consultas de {args.lote}" if args.lote else ""),
              "", f"| Categoria | Consultas | Peso da imagem | NDCG@{k} | recall@{k} | MRR |", "|---|---|---|---|---|---|"]
    for categoria in categorias:
        doCat = [c for c in gabarito if c.filtros.get("categoria", "") == categoria]
        resultados = []
        for peso in pesos:
            try:
                r = avaliar(arm, embedder, doCat, ("fusao",), k=k, peso_imagem=peso, fonte=args.fonte)
            except ValueError:
                continue
            m = r["modos"]["fusao"]
            resultados.append((peso, r["consultas"], m))
        if not resultados:
            continue
        if comparar:
            secoes_comparacao.append(_secao_comparacao(categoria, resultados, comparar, k))
        melhor = max(resultados, key=lambda x: x[2][f"ndcg@{k}"])[0]
        for peso, n, m in resultados:
            marca = " ← maior NDCG" if peso == melhor else ""
            linhas.append(f"| {categoria} | {n} | {peso:g}{marca} | {m[f'ndcg@{k}']:.3f} | {m[f'recall@{k}']:.3f} | "
                          f"{m['mrr']:.3f} |")
    print("\n".join(linhas + [l for s in secoes_comparacao for l in s]))



def _secao_comparacao(categoria: str, resultados: list, comparar: list[float], k: int) -> list[str]:
    """NDCG de cada consulta nos dois pesos e o intervalo da diferença (bootstrap pareado)."""
    por_peso = {peso: m["por_consulta"] for peso, _, m in resultados}
    a, b = comparar
    if a not in por_peso or b not in por_peso:
        return ["", f"{categoria}: sem consultas com produto relevante para comparar {a:g} e {b:g}."]
    na = {c["id"]: c[f"ndcg@{k}"] for c in por_peso[a]}
    nb = {c["id"]: c[f"ndcg@{k}"] for c in por_peso[b]}
    textos = {c["id"]: c["texto"] for c in por_peso[a]}
    cmp = comparacao_pareada(na, nb)
    linhas = ["", f"Comparação pareada · {categoria} · peso {b:g} menos peso {a:g} (NDCG@{k})", "",
              f"| Consulta | peso {a:g} | peso {b:g} | diferença |", "|---|---|---|---|"]
    for i in sorted(cmp["por_consulta"], key=lambda i: -cmp["por_consulta"][i]):
        linhas.append(f"| {textos[i]} | {na[i]:.3f} | {nb[i]:.3f} | {cmp['por_consulta'][i]:+.3f} |")
    baixo, alto = cmp["ic95"]
    linhas += ["", f"Diferença média: {cmp['diferenca']:+.3f} · IC 95% (bootstrap pareado): {baixo:+.3f} a {alto:+.3f} · "
               f"{cmp['consultas']} consultas: {cmp['b_melhor']} melhores com {b:g}, {cmp['a_melhor']} com {a:g}, "
               f"{cmp['empates']} empates"]
    if cmp["inclui_zero"]:
        linhas.append(f"→ O intervalo inclui zero: com estas consultas, {a:g} e {b:g} não se distinguem.")
    else:
        lado = b if cmp["diferenca"] > 0 else a
        linhas.append(f"→ O intervalo não inclui zero: {lado:g} é melhor nestas consultas.")
    if cmp["consultas"] < 10:
        linhas.append(f"  Com {cmp['consultas']} consultas o intervalo é grosseiro (poucos sorteios diferentes possíveis); "
                      "trate como indicação, não como prova.")
    return linhas



def cmd_rotular(cfg: Config, arm: Armazenamento, args) -> None:
    embedder = criar_embedder(cfg.embedder, cfg.texto_item)
    gabarito = carregar_gabarito(cfg.gabarito)
    if args.lote or args.html:
        if not (args.lote and args.html):
            sys.exit("Use --lote e --html juntos: --lote avaliacao/consultas-escolha.yaml --html avaliacao/rotular-escolha.html")
        return _rotular_em_pagina(cfg, arm, embedder, gabarito, args)
    if not args.consulta:
        sys.exit("Passe uma consulta, ou --lote e --html para rotular várias numa página.")
    consulta = obter_ou_criar(gabarito, args.consulta, _filtros_dict(args), args.perfil or "")
    itens = pool_para_rotular(arm, embedder, consulta.texto, consulta.filtros_obj(), args.profundidade)
    try:
        rotular(consulta, itens)
    finally:  # salva mesmo se você interromper com Ctrl+C
        salvar_gabarito(cfg.gabarito, gabarito)
        relevantes = sum(1 for n in consulta.notas_humanas.values() if n >= 2)
        print(f"\nSalvo: {len(consulta.notas_humanas)} notas suas nesta consulta ({relevantes} com nota >= 2).")



def cmd_importar_notas(cfg: Config, arm: Armazenamento, args) -> None:
    gabarito = carregar_gabarito(cfg.gabarito)
    notas, consultas = importar_notas(gabarito, Path(args.arquivo))
    salvar_gabarito(cfg.gabarito, gabarito)
    print(f"{notas} notas de {consultas} consultas juntadas a {cfg.gabarito}.")



def cmd_julgar(cfg: Config, arm: Armazenamento, args) -> None:
    embedder = criar_embedder(cfg.embedder, cfg.texto_item)
    juiz = _juiz(cfg)
    gabarito = carregar_gabarito(cfg.gabarito)
    if args.lote:
        alvo = [c for c, _ in _consultas_do_lote(gabarito, Path(args.lote))]
    elif args.consulta:
        alvo = [obter_ou_criar(gabarito, args.consulta, _filtros_dict(args), args.perfil or "")]
    else:
        alvo = gabarito
    if not alvo:
        sys.exit("O gabarito está vazio. Comece com `mini-lcm rotular` (ou passe uma consulta para `julgar`).")
    reg = julgar_pendentes(alvo, arm, embedder, juiz, juiz.versao_rubrica, apenas_rotulados=args.apenas_rotulados,
                           profundidade=args.profundidade, limite=args.limite,
                           salvar=lambda: salvar_gabarito(cfg.gabarito, gabarito))
    if reg.itens or reg.falhas:
        arm.registrar_custo(reg)
    custo = f"US$ {reg.custo_usd:.4f}" if cfg.juiz.preco_entrada_1m else "preço não configurado no .env"
    print(f"{reg.itens} julgamentos novos com {juiz.modelo} ({reg.falhas} falhas), "
          f"{reg.tokens} tokens, {custo}, {reg.segundos:.0f}s")



def cmd_concordancia(cfg: Config, arm: Armazenamento, args) -> None:
    gabarito = carregar_gabarito(cfg.gabarito)
    medir = gabarito
    if args.lote:
        chaves = {(c["texto"], json.dumps(c["filtros"], sort_keys=True)) for c in carregar_lote(Path(args.lote))}
        medir = [c for c in gabarito if (c.texto, json.dumps(c.filtros, sort_keys=True)) in chaves]
    rel = concordancia(medir, kappa_minimo=args.kappa_minimo, min_pares=args.min_pares, origem=args.origem)
    print(f"Conjunto: {args.origem}" + (f" · só as consultas de {args.lote}" if args.lote else "") + "\n")
    print(relatorio_concordancia_texto(rel))
    try:
        versao = hash_rubrica(carregar_rubrica(cfg.rubrica))
        antigas = sum(1 for c in gabarito for j in c.notas_ia.values() if j.get("rubrica") != versao)
        if antigas:
            print(f"\nAtenção: {antigas} notas da IA são de uma versão antiga da rubrica. Rode `mini-lcm julgar`.")
    except FileNotFoundError:
        pass



def cmd_revisar(cfg: Config, arm: Armazenamento, args) -> None:
    gabarito = carregar_gabarito(cfg.gabarito)
    try:
        alteradas = revisar(gabarito, _itens_do_gabarito(arm, gabarito), distancia_minima=args.distancia)
    finally:
        salvar_gabarito(cfg.gabarito, gabarito)
    print(f"\n{alteradas} notas suas alteradas. Rode `mini-lcm concordancia` de novo.")



def cmd_auditar(cfg: Config, arm: Armazenamento, args) -> None:
    gabarito = carregar_gabarito(cfg.gabarito)
    amostra = amostra_auditoria(gabarito, args.amostra)
    if not amostra:
        sys.exit("Não há pares julgados só pela IA. Rode `mini-lcm julgar` antes.")
    try:
        feitos = auditar(gabarito, _itens_do_gabarito(arm, gabarito), amostra)
    finally:
        salvar_gabarito(cfg.gabarito, gabarito)
    print(f"\n{feitos} pares auditados. Veja: mini-lcm concordancia --origem auditoria --min-pares 20")



def cmd_avaliar(cfg: Config, arm: Armazenamento, args) -> None:
    embedder = criar_embedder(cfg.embedder, cfg.texto_item)
    gabarito = _so_do_lote(carregar_gabarito(cfg.gabarito), args.lote)
    if args.fonte != "humano":
        calib = concordancia(gabarito)
        if not calib.aprovado:
            print(f"Atenção: o juiz não passou no critério de kappa ({calib.motivo}). Ele é usado para comparar "
                  f"configurações de busca, com as ressalvas de docs/decisoes.md (27/11).\n")
    if args.pesos:
        return _grade_de_pesos(arm, embedder, gabarito, args)
    modos = tuple(m.strip() for m in args.modos.split(","))
    peso = args.peso_imagem if args.peso_imagem is not None else {c.slug: c.peso_imagem for c in cfg.categorias}
    rel = avaliar(arm, embedder, gabarito, modos, k=args.k, peso_imagem=peso, fonte=args.fonte)
    texto = relatorio_markdown(rel)
    print(texto)
    if args.salvar:
        Path(args.salvar).parent.mkdir(parents=True, exist_ok=True)
        Path(args.salvar).write_text(f"# Avaliação da busca ({embedder.nome})\n\n{texto}\n", encoding="utf-8")
        print(f"\nSalvo em {args.salvar}")



def cmd_graficos(cfg, arm, args) -> None:
    from ..graficos import PERGUNTAS, avisos, ler_grades, salvar_png, texto_terminal

    texto = sys.stdin.read() if args.arquivo == "-" else Path(args.arquivo).read_text(encoding="utf-8")
    blocos = ler_grades(texto)
    if not blocos:
        sys.exit("Nenhuma tabela de grade encontrada. Use a saída de: mini-lcm avaliar --pesos ...")
    for aviso in avisos(blocos):
        print(aviso)
    print(texto_terminal(blocos, args.metrica))
    if args.png:
        for caminho in salvar_png(blocos, Path(args.png), args.metrica):
            print(f"PNG: {caminho}")
    if not args.sem_perguntas:
        print("\n" + PERGUNTAS)


def registrar(sub) -> None:
    """Declara os comandos deste grupo e a função que executa cada um."""
    s = sub.add_parser("rotular", help="passo 1: você dá notas de 0 a 3 aos resultados de uma consulta")
    s.add_argument("consulta", nargs="?")
    args_filtros(s)
    s.add_argument("--perfil", help='quem busca e com que intenção, ex.: "colecionadora adulta"')
    s.add_argument("--profundidade", type=int, default=20, help="quantos resultados de cada modo entram no pool")
    s.add_argument("--lote", help="YAML com várias consultas (ex.: avaliacao/consultas-escolha.yaml); exige --html")
    s.add_argument("--html", help="grava uma página de rotulagem com fotos em vez de perguntar no terminal")
    s.add_argument("--amostra", type=int,
                   help="só N produtos já julgados pela IA: metade ao acaso (calibração), metade estratificada (auditoria)")
    s.add_argument("--sem-auditoria", action="store_true",
                   help="com --amostra: todos sorteados ao acaso (para aumentar o conjunto de calibração)")
    s.set_defaults(func=cmd_rotular)

    s = sub.add_parser("importar-notas", help="junta ao gabarito as notas baixadas da página de rotulagem")
    s.add_argument("arquivo")
    s.set_defaults(func=cmd_importar_notas)

    s = sub.add_parser("julgar", help="passo 2 e escala: a IA dá notas de 0 a 3")
    s.add_argument("consulta", nargs="?", help="sem consulta: julga todas as do gabarito")
    s.add_argument("--lote", help="YAML de consultas (ex.: avaliacao/consultas-escolha.yaml): cria e julga todas")
    args_filtros(s)
    s.add_argument("--perfil")
    s.add_argument("--apenas-rotulados", action="store_true", help="só os pares que você já rotulou (calibração)")
    s.add_argument("--profundidade", type=int, default=20)
    s.add_argument("--limite", type=int, help="máximo de julgamentos nesta rodada (controle de custo)")
    s.set_defaults(func=cmd_julgar)

    s = sub.add_parser("concordancia", help="passo 3: o quanto a IA concorda com você")
    s.add_argument("--origem", choices=["rotulagem", "auditoria", "todos"], default="rotulagem")
    s.add_argument("--kappa-minimo", type=float, default=0.6)
    s.add_argument("--min-pares", type=int, default=50)
    s.add_argument("--lote", help="mede só as consultas deste YAML (ex.: as de conferência, que não guiaram nenhuma escolha)")
    s.set_defaults(func=cmd_concordancia)

    s = sub.add_parser("revisar", help="passo 4: você arbitra as discordâncias, vendo a justificativa da IA")
    s.add_argument("--distancia", type=int, default=1, help="só discordâncias de pelo menos N pontos")
    s.set_defaults(func=cmd_revisar)

    s = sub.add_parser("auditar", help="você dá nota, às cegas, a uma amostra do que só a IA julgou")
    s.add_argument("--amostra", type=int, default=30)
    s.set_defaults(func=cmd_auditar)

    s = sub.add_parser("avaliar", help="recall@k, MRR e NDCG@k de cada modo de busca")
    s.add_argument("--modos", default=",".join(MODOS))
    s.add_argument("--fonte", choices=["humano", "ia", "combinado"], default="combinado")
    s.add_argument("-k", type=int, default=10)
    s.add_argument("--peso-imagem", type=float, help="um peso para todas (padrão: o de cada categoria em categorias.yaml)")
    s.add_argument("--lote", help="só as consultas deste YAML (ex.: avaliacao/consultas-escolha.yaml)")
    s.add_argument("--pesos", help='grade de pesos da imagem na fusão, por categoria, ex.: "0,0.1,0.2,0.3,0.5"')
    s.add_argument("--comparar", help='dois pesos da grade, ex.: "0.7,1": NDCG por consulta e intervalo de 95%% '
                                      'da diferença (bootstrap pareado), por categoria')
    s.add_argument("--salvar", help="caminho de um .md para guardar o relatório")
    s.set_defaults(func=cmd_avaliar)

    s = sub.add_parser("graficos", help="gráficos das grades de peso (saída de avaliar --pesos)")
    s.add_argument("arquivo", help="arquivo com a saída do avaliar, ou - para ler de um pipe")
    s.add_argument("--metrica", choices=["ndcg", "recall", "mrr"], default="ndcg")
    s.add_argument("--png", help="pasta para salvar um PNG por gráfico (exige o extra graficos)")
    s.add_argument("--sem-perguntas", action="store_true", help="não imprime as perguntas de leitura")
    s.set_defaults(func=cmd_graficos, sem_armazenamento=True)
