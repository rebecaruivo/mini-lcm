# Resultados dos testes

Execução da suíte inteira com `pytest`, sem rede e sem modelos reais (os testes usam um
embedder falso e determinístico, conforme o README). O objetivo é conferir que a última
versão do código não quebrou nenhum comportamento coberto.

## Execução de 9 de dezembro de 2026

```bash
python -m pytest -q
```

| Item | Resultado |
|---|---|
| Passaram | 133 |
| Pulados | 5 |
| Falharam | 0 |
| Tempo | 2,5 s |
| Python | 3.14.10 |
| pytest | 9.2.0 |

```
133 passed, 5 skipped, 1 warning in 2.51s
```

**Os 5 pulados** são os testes do Postgres (`tests/test_postgres.py`), que só rodam com um
banco de teste configurado: `DATABASE_URL_TESTE=postgresql://... pytest tests/test_postgres.py`.
Sem essa variável, eles se pulam sozinhos para não apagar dados por engano.

**O único aviso** vem do PyTorch: `Can't initialize NVML`, porque a máquina da execução não
tinha GPU acessível. Não afeta os testes, que não dependem de CUDA.

## Cobertura por módulo

Contagem de testes coletados em cada arquivo:

| Arquivo | Testes |
|---|---|
| `tests/test_recomendacao.py` | 35 |
| `tests/test_avaliacao.py` | 14 |
| `tests/test_busca.py` | 13 |
| `tests/test_amazon.py` | 12 |
| `tests/test_sinteticas.py` | 12 |
| `tests/test_calibracao.py` | 10 |
| `tests/test_juiz.py` | 9 |
| `tests/test_rotulagem_html.py` | 9 |
| `tests/test_graficos.py` | 5 |
| `tests/test_postgres.py` | 5 (pulados sem `DATABASE_URL_TESTE`) |
| `tests/test_clip_local.py` | 4 |
| `tests/test_config.py` | 3 |
| `tests/test_treino.py` | 3 |
| `tests/test_gemma.py` | 2 |
| `tests/test_migracao.py` | 2 |
| **Total** | **138** |

O cache do pytest (`.pytest_cache/`, fora do git) já registrava uma execução anterior no
mesmo dia, sem falhas; esta rodada confirmou o mesmo resultado.
