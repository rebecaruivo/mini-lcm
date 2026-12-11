# Varredura do fine-tuning · noite

Seleção pelo acompanhamento (buscas sintéticas de produtos fora do treino), no melhor ponto entre as épocas. O gabarito confirma só o vencedor.

Modelo original (antes de qualquer treino): NDCG@10 do acompanhamento = 0.3425

| Treino | Perda | Lote | Taxa | Neg. difíceis | Semente | Melhor época | NDCG@10 | recall@10 | min |
|---|---|---|---|---|---|---|---|---|---|
| cached64-lr5e-5 | cached | 64 | 5e-05 | não | 0 | 2.0 | 0.3884 | 0.4971 | 10 |
| cached64-lr2e-5 | cached | 64 | 2e-05 | não | 0 | 1.0 | 0.3784 | 0.4806 | 10 |
| mnrl16-lr5e-5 | mnrl | 16 | 5e-05 | não | 0 | 3.0 | 0.3761 | 0.4864 | 8 |
| mnrl16-lr2e-5 | mnrl | 16 | 2e-05 | não | 0 | 1.0 | 0.3737 | 0.4797 | 9 |
| cached64-negdif-lr2e-5 | cached | 64 | 2e-05 | sim | 0 | 3.0 | 0.3713 | 0.4706 | 26 |
| mnrl16-lr1e-5 | mnrl | 16 | 1e-05 | não | 0 | 2.0 | 0.3658 | 0.4665 | 9 |
| cached64-lr2e-5-s1 | falhou (ver dados/varredura/cached64-lr2e-5-s1/erro.txt) | | | | | | | | |
| cached64-lr2e-5-s2 | falhou (ver dados/varredura/cached64-lr2e-5-s2/erro.txt) | | | | | | | | |

**Observação:** as duas execuções com semente 1 e 2 falharam antes do treino, ao baixar o kernel de ativação: o Hugging Face respondeu 429 (limite de requisições). Não é erro de configuração do treino; rodar de novo deve bastar. Sem elas, a checagem de sensibilidade à semente ficou incompleta.
