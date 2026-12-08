import json

import numpy as np
import pytest

from mini_lcm import sinteticas as s
from mini_lcm.modelos import Item


def _item(id, titulo, categoria="bonecas", lancamento=None, **atributos):
    return Item(id=id, categoria=categoria, titulo=titulo, preco=None, moeda=None, condicao="novo",
                vendedor_id=None, link=None, foto_url=None, atributos=atributos, lancamento=lancamento)


def test_geracao_monster_high_pela_data():
    assert s.geracao_monster_high(_item("a", "Monster High Draculaura", lancamento="2012-07-01")) == "G1"
    assert s.geracao_monster_high(_item("b", "Monster High Frankie", lancamento="2016-05-01")) is None  # transição
    assert s.geracao_monster_high(_item("c", "Monster High Clawdeen", lancamento="2018-01-01")) == "G2"
    assert s.geracao_monster_high(_item("d", "Monster High Lagoona", lancamento="2023-03-01")) == "G3"
    assert s.geracao_monster_high(_item("e", "Monster High Ghoulia")) is None  # sem data
    assert s.geracao_monster_high(_item("f", "Barbie Dreamhouse", lancamento="2012-01-01")) is None


def test_prompt_traz_o_produto_e_a_geracao_so_quando_existe():
    g1 = s.prompt_do_produto(_item("a", "Monster High Draculaura", lancamento="2012-07-01", Loja="Mattel"))
    assert "Título: Monster High Draculaura" in g1 and "Loja: Mattel" in g1
    assert "Geração (calculada pela data de lançamento): G1" in g1 and "monster high g1" in g1
    outro = s.prompt_do_produto(_item("b", "Baby Alive Doll"))
    assert "Geração" not in outro and "<produto>" in outro


def test_corpo_do_lote_uma_requisicao_por_produto_com_chave():
    corpo = s.corpo_do_lote([_item("a", "X Y"), _item("b", "Z W")])
    reqs = corpo["batch"]["input_config"]["requests"]["requests"]
    assert [r["metadata"]["key"] for r in reqs] == ["a", "b"]
    assert reqs[0]["request"]["generation_config"]["response_mime_type"] == "application/json"


def test_escolha_estavel_por_categoria():
    itens = [_item(f"b{i}", f"boneca {i}") for i in range(10)] + [_item(f"p{i}", f"placa {i}", "placas") for i in range(10)]
    a = s.escolher_produtos(itens, 3, semente=1)
    assert [i.id for i in a] == [i.id for i in s.escolher_produtos(itens, 3, semente=1)]
    assert sum(i.categoria == "bonecas" for i in a) == 3 and sum(i.categoria == "placas" for i in a) == 3
    com_geracao = itens + [_item("mh", "Monster High Draculaura", lancamento="2012-01-01")]
    assert "mh" in {i.id for i in s.escolher_produtos(com_geracao, 3, semente=1)}  # entra sempre


def test_interpretar_descarta_nulos_copias_e_tamanho():
    item = _item("a", "Monster High Draculaura Doll with Pet Bat")
    resp = json.dumps({"nome": "Monster High Draculaura!", "visual": "boneca de cabelo rosa e preto",
                       "funcional": None, "intencao": "presente"})
    assert s.interpretar(resp, item) == {"visual": "boneca de cabelo rosa e preto"}
    # "monster high draculaura" só repete o título; "presente" tem 1 palavra; funcional é null
    assert s.interpretar("isto não é json", item) == {}


def test_respostas_nos_dois_caminhos_da_api():
    entrada = [{"metadata": {"key": "a"}, "response": {"candidates": [{"content": {"parts": [{"text": "{}"}]}}],
                                                       "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 3}}},
               {"metadata": {"key": "b"}, "error": {"message": "falhou"}}]
    for lote in ({"response": {"inlinedResponses": {"inlinedResponses": entrada}}},
                 {"dest": {"inlinedResponses": entrada}}):
        assert s.respostas(lote) == {"a": "{}"}
        assert s.uso_de_tokens(lote) == (10, 3)
    assert s.estado({"metadata": {"state": "BATCH_STATE_RUNNING"}}) == "BATCH_STATE_RUNNING"
    assert s.estado({"state": "JOB_STATE_SUCCEEDED"}) == "JOB_STATE_SUCCEEDED"


def test_pares_separados_por_produto_e_com_documento_do_modelo():
    itens = {f"b{i}": _item(f"b{i}", f"Produto {i}", Loja="Loja") for i in range(20)}
    resp = json.dumps({"nome": "marca linha modelo", "visual": "boneca azul grande", "funcional": None, "intencao": None})
    pares = s.montar_pares({i: resp for i in itens}, itens, frac_acompanhamento=0.1)
    acompanhamento = {p.item_id for p in pares if p.conjunto == "acompanhamento"}
    assert len(acompanhamento) == 2
    assert not acompanhamento & {p.item_id for p in pares if p.conjunto == "treino"}  # produto não se divide
    assert pares[0].documento == "title: Produto 0 | text: Loja: Loja"


class _EmbedderFalso:
    def consulta(self, texto, canal):
        v = np.array([texto.count("rosa"), texto.count("placa"), 1.0])
        return v / np.linalg.norm(v)


def test_remove_buscas_parecidas_com_o_gabarito():
    pares = [s.Par("a", "bonecas", "visual", "boneca rosa", "treino"), s.Par("b", "placas", "nome", "placa rtx", "treino")]
    mantidos, removidos = s.remover_vazamento(pares, ["cabelo rosa"], _EmbedderFalso(), limiar=0.99)
    assert [p.consulta for p in mantidos] == ["placa rtx"] and removidos[0][0] == "boneca rosa"


class _Sessao:
    def __init__(self):
        self.enviado = None

    def post(self, url, json, headers, timeout):
        assert "x-goog-api-key" in headers and "key=" not in url  # chave só no cabeçalho
        self.enviado = json
        return _Resp({"name": "batches/123"})

    def get(self, url, headers, timeout):
        assert url.endswith("/batches/123")
        return _Resp({"metadata": {"state": "BATCH_STATE_SUCCEEDED"}})


class _Resp:
    ok = True
    status_code = 200
    text = ""

    def __init__(self, dados):
        self.dados = dados

    def raise_for_status(self):
        pass

    def json(self):
        return self.dados


def test_cliente_envia_e_consulta():
    sessao = _Sessao()
    c = s.ClienteLote("chave", sessao=sessao)
    assert c.enviar(s.corpo_do_lote([_item("a", "X Y")])) == "batches/123"
    assert s.estado(c.consultar("batches/123")).endswith("SUCCEEDED")
    with pytest.raises(ValueError):
        s.ClienteLote("")


def test_erro_da_api_mostra_a_mensagem():
    class Erro(_Resp):
        ok, status_code, text = False, 400, '{"error": {"message": "campo desconhecido"}}'

    class Sessao(_Sessao):
        def post(self, url, json, headers, timeout):
            return Erro({})

    with pytest.raises(RuntimeError, match="400.*campo desconhecido"):
        s.ClienteLote("chave", sessao=Sessao()).enviar({})


def test_gerar_direto_retoma_e_para_no_limite():
    texto = json.dumps({"nome": "a b", "visual": None, "funcional": None, "intencao": None})

    class Sessao:
        def __init__(self, codigos):
            self.codigos, self.chamadas = list(codigos), 0

        def post(self, url, json, headers, timeout):
            assert url.endswith(":generateContent") and "x-goog-api-key" in headers
            self.chamadas += 1
            codigo = self.codigos.pop(0) if self.codigos else 200
            r = _Resp({"candidates": [{"content": {"parts": [{"text": texto}]}}]})
            r.status_code, r.ok = codigo, codigo == 200
            return r

    itens = [_item(f"b{i}", f"Produto {i}") for i in range(3)]
    salvos = []
    sessao = Sessao([])
    r = s.gerar_direto(itens, {"b0": "já"}, "chave", pausa_s=0, salvar=salvos.append, sessao=sessao, avisar=lambda m: None)
    assert sessao.chamadas == 2 and r["b0"] == "já" and set(r) == {"b0", "b1", "b2"} and salvos
    # 429 quatro vezes seguidas: para sem perder o que já tinha
    r = s.gerar_direto(itens, {"b0": "já"}, "chave", pausa_s=0, sessao=Sessao([429] * 4), avisar=lambda m: None,
                       espera_429_s=0)
    assert r == {"b0": "já"}


def test_gerar_com_ollama_usa_o_mesmo_prompt_e_le_message_content():
    texto = json.dumps({"nome": "marca linha", "visual": None, "funcional": None, "intencao": None})

    class Sessao:
        def post(self, url, json, timeout, headers=None):
            assert url == "http://localhost:11434/api/chat" and headers is None  # sem chave
            assert json["model"] == "gemma3:12b" and json["format"]["required"] == list(s.TIPOS)
            assert "<produto>" in json["messages"][0]["content"]
            r = _Resp({"message": {"content": texto}})
            return r

    r = s.gerar_direto([_item("a", "Produto A")], {}, "", "gemma3:12b", pausa_s=0, sessao=Sessao(),
                       avisar=lambda m: None, motor="ollama")
    assert r == {"a": texto}
