import json

import pytest

from mini_lcm import treino


def _pares(tmp_path):
    linhas = [
        {"item_id": "a", "categoria": "bonecas", "tipo": "visual", "consulta": "boneca rosa", "conjunto": "treino",
         "documento": "title: A | text: none"},
        {"item_id": "a", "categoria": "bonecas", "tipo": "nome", "consulta": "marca a", "conjunto": "treino",
         "documento": "title: A | text: none"},
        {"item_id": "b", "categoria": "placas", "tipo": "nome", "consulta": "placa b", "conjunto": "acompanhamento",
         "documento": "title: B | text: none"},
    ]
    caminho = tmp_path / "pares.jsonl"
    caminho.write_text("\n".join(json.dumps(l) for l in linhas), encoding="utf-8")
    return caminho


def test_carrega_e_separa_os_conjuntos(tmp_path):
    t, a = treino.carregar_pares(_pares(tmp_path))
    assert len(t) == 2 and len(a) == 1
    assert "2 pares de 1 produtos" in treino.resumo_dos_pares(t, a)


def test_acompanhamento_busca_contra_todos_os_produtos(tmp_path):
    t, a = treino.carregar_pares(_pares(tmp_path))
    consultas, corpus, relevantes = treino.dados_de_acompanhamento(t, a)
    assert consultas == {"q0": "placa b"}
    assert set(corpus) == {"a", "b"}  # o produto de treino entra como distrator
    assert relevantes == {"q0": {"b"}}


def test_sem_dependencias_de_treino_avisa_o_que_instalar(tmp_path, monkeypatch):
    import builtins

    original = builtins.__import__

    def falso(nome, *a, **k):
        if nome in ("torch", "datasets", "sentence_transformers"):
            raise ImportError(nome)
        return original(nome, *a, **k)

    monkeypatch.setattr(builtins, "__import__", falso)
    with pytest.raises(RuntimeError, match="pip install"):
        treino.treinar(_pares(tmp_path), tmp_path / "saida")
