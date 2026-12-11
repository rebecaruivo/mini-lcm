import json
import subprocess

import pytest

from mini_lcm import varredura as v

CONFIG = """
padrao: {epocas: 2, lote: 16, perda: mnrl, semente: 0, registro: none}
treinos:
  - {nome: a, taxa: 1.0e-5}
  - {nome: b, taxa: 2.0e-5, perda: cached, lote: 64, negativos_dificeis: true}
"""


def _cfg(tmp_path):
    c = tmp_path / "noite.yaml"
    c.write_text(CONFIG, encoding="utf-8")
    return c


def test_padrao_aplicado_e_comando_montado(tmp_path):
    a, b = v.carregar_config(_cfg(tmp_path))
    assert a["epocas"] == 2 and b["lote"] == 64 and b["perda"] == "cached"
    cmd = v.comando(b, tmp_path / "pares.jsonl", tmp_path / "var")
    assert "--sem-salvar" in cmd and "--negativos-dificeis" in cmd
    assert cmd[cmd.index("--perda") + 1] == "cached" and cmd[cmd.index("--taxa") + 1] == "2e-05"
    assert v.minutos_estimados(b) > v.minutos_estimados(a)


def test_nome_repetido_e_recusado(tmp_path):
    c = tmp_path / "x.yaml"
    c.write_text("treinos:\n  - {nome: a}\n  - {nome: a}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="repetido"):
        v.carregar_config(c)


def _resultado(ndcgs):
    return {"antes": {"cosine_ndcg@10": 0.34}, "epocas": len(ndcgs), "segundos": 300,
            "por_epoca": [{"epoca": i + 1, "cosine_ndcg@10": n, "cosine_recall@10": n + 0.1}
                          for i, n in enumerate(ndcgs)]}


def test_rodar_pula_feitos_segue_apos_falha_e_relata(tmp_path, monkeypatch):
    monkeypatch.setattr(v, "conferir", lambda *a, **k: [])
    pasta = tmp_path / "var"
    (pasta / "a").mkdir(parents=True)
    (pasta / "a" / "treino.json").write_text(json.dumps(_resultado([0.36, 0.38, 0.37])), encoding="utf-8")
    chamados = []

    def executar(cmd, capture_output, text):
        chamados.append(cmd[cmd.index("--saida") + 1])
        return subprocess.CompletedProcess(cmd, 1, "", "CUDA out of memory")

    linhas = v.rodar(_cfg(tmp_path), tmp_path / "pares.jsonl", pasta, avisar=lambda m: None, executar=executar)
    assert chamados == [str(pasta / "b")]  # "a" já estava feito
    assert "out of memory" in (pasta / "b" / "erro.txt").read_text(encoding="utf-8")
    assert linhas[0]["melhor"] == {"epoca": 2, "ndcg@10": 0.38, "recall@10": 0.48}  # melhor época, não a última
    texto = v.relatorio(linhas)
    assert "| a |" in texto and "falhou" in texto and "0.34" in texto


def test_relatorio_mede_o_ruido_entre_sementes():
    linhas = [{"nome": n, "cfg": {"perda": "cached", "lote": 64, "taxa": 2e-5, "semente": s},
               "resultado": _resultado([x]), "melhor": {"epoca": 1, "ndcg@10": x, "recall@10": x}}
              for n, s, x in (("s0", 0, 0.40), ("s1", 1, 0.41), ("s2", 2, 0.395))]
    assert "até 0.015" in v.relatorio(linhas)


def test_conferir_aponta_pares_ausentes(tmp_path):
    problemas = v.conferir([{"nome": "a"}], tmp_path / "nao-existe.jsonl", tmp_path / "var", avisar=lambda m: None)
    assert any("Pares não encontrados" in p for p in problemas)
