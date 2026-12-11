# Passo a passo: da instalação aos números do README

Tempo total estimado: uma tarde, quase toda esperando downloads e modelos.
O trabalho manual de verdade é o passo 7 (rotular), umas 2 horas.

## 0. Pré-requisitos
- Python 3.11 ou mais novo (`python3 --version`).
- Uns 20 GB livres em disco (os arquivos da Amazon são grandes).
- Uma chave do Gemini: https://aistudio.google.com/apikey

## 1. Instalar
```bash
cd mini-lcm
python3 -m venv .venv
source .venv/bin/activate          # no Windows: .venv\Scripts\activate
pip install -e ".[clip,dev]"
pytest                             # deve terminar com "passed" (alguns "skipped" são normais)
```

## 2. Configurar
```bash
cp .env.example .env
```
No `.env`, preencha `GEMINI_API_KEY`. Para o custo sair em dólar, copie os
preços do `gemini-3.5-flash-lite` (entrada e saída, por 1 milhão de tokens)
de https://ai.google.dev/gemini-api/docs/pricing para `JUIZ_PRECO_ENTRADA_1M`
e `JUIZ_PRECO_SAIDA_1M`. Deixe `DATABASE_URL` vazio por enquanto.

## 3. Baixar os dados
```bash
bash scripts/baixar_amazon.sh
```
Pode levar bastante tempo (Electronics é o maior). Se cair, rode de novo: ele continua de onde parou.

## 4. Conferir os filtros das categorias
```bash
mini-lcm inspecionar Toys_and_Games
mini-lcm inspecionar Electronics
```
Procure na lista os nomes que correspondem a bonecas e a placas de vídeo e
confira se batem com `categorias_contem` em `categorias.yaml`. Se o nome real
for diferente (ex.: "Fashion Dolls" ou "Graphics Cards" escritos de outro
jeito), corrija o YAML.

## 5. Importar e indexar
A importação escolhe usuários com histórico (`selecao: usuarios` no `categorias.yaml`)
e passa duas vezes pelo arquivo de avaliações: espere de 10 a 40 minutos por categoria
(Electronics é a mais demorada). Se você já tinha importado com a versão antiga, rode
de novo: o catálogo de cada categoria é substituído, e os vetores de quem continua são
mantidos.
```bash
mini-lcm -v importar     # o -v mostra o progresso (milhões de linhas lidas)
mini-lcm status          # quantos produtos, avaliações e usuários entraram
mini-lcm indexar         # na 1ª vez baixa ~1 GB de modelos; as fotos levam mais tempo
```
Se `indexar` for interrompido, rode de novo: ele só processa o que falta.

## 6. Testar a busca
```bash
mini-lcm buscar "boneca gótica de cabelo rosa" --categoria bonecas
mini-lcm buscar "boneca gótica de cabelo rosa" --categoria bonecas --modo texto
mini-lcm buscar "boneca gótica de cabelo rosa" --categoria bonecas --modo imagem
mini-lcm buscar "placa boa para jogar em 1080p" --categoria placas-de-video --preco-max 300
```
Anote as buscas em que os modos divergem: são casos úteis para analisar o comportamento de cada canal.

## 6b. Escolher a variante de embedding do texto (antes de rotular)
O primeiro teste mostrou o canal de texto fraco (ver `docs/decisoes.md`).
Compare três variantes. Só o texto é reindexado; as fotos são reaproveitadas.
```bash
# variante atual
mini-lcm sondar "monster high" barbie troll "baby doll" "american girl" --categoria bonecas --salvar docs/sondagem.md

# variante 1: só título + loja (~10 min de indexação)
TEXTO_ITEM=titulo mini-lcm indexar --canal texto
TEXTO_ITEM=titulo mini-lcm sondar "monster high" barbie troll "baby doll" "american girl" --categoria bonecas --salvar docs/sondagem.md

# variante 2: modelo de texto dedicado (baixa ~500 MB na 1ª vez)
EMBEDDER=clip+e5 mini-lcm indexar --canal texto
EMBEDDER=clip+e5 mini-lcm sondar "monster high" barbie troll "baby doll" "american girl" --categoria bonecas --salvar docs/sondagem.md

# variante 3: as duas mudanças juntas
EMBEDDER=clip+e5 TEXTO_ITEM=titulo mini-lcm indexar --canal texto
EMBEDDER=clip+e5 TEXTO_ITEM=titulo mini-lcm sondar "monster high" barbie troll "baby doll" "american girl" --categoria bonecas --salvar docs/sondagem.md
```
Faça o mesmo para placas de vídeo, com termos como `"rtx 4060" "rx 7600" "gtx 1650" asus msi`.
Escolha a variante com melhor acerto e faixa de similaridade mais larga,
grave a escolha no `.env` (`EMBEDDER=` e `TEXTO_ITEM=`) e teste as buscas descritivas do passo 6 de novo.
Resultado e escolha (e5 com título): [sondagem.md](sondagem.md).

## 6c. Fase 2: personalização
Guia completo, com os conceitos: [fase-2-personalizacao.md](fase-2-personalizacao.md).
```bash
# quem tem mais histórico (escolha 2 ou 3 usuários bem diferentes para os exemplos)
mini-lcm usuarios --categoria bonecas

# o histórico de um usuário e o que o sistema recomenda, com o motivo
mini-lcm perfil USUARIO --categoria bonecas
mini-lcm perfil USUARIO --categoria bonecas --metodo coocorrencia

# a mesma busca para duas pessoas diferentes
mini-lcm buscar "boneca colecionável" --categoria bonecas --usuario USUARIO_1
mini-lcm buscar "boneca colecionável" --categoria bonecas --usuario USUARIO_2

# escolha de parâmetros no conjunto de escolha (cortes mais antigos; a conferência não é usada)
for j in 30 90 180 365 730; do mini-lcm avaliar-recomendacao --categoria bonecas --escolha --metodos em_alta --janela-dias $j; done
for mv in 1 2 3; do for p in 0.25 0.5 1 2 4; do
  mini-lcm avaliar-recomendacao --categoria bonecas --escolha --metodos hibrido_alta --meia-vida $mv --peso-em-alta $p
done; done
for v in 0 1 2 3 4 5; do mini-lcm avaliar-recomendacao --categoria bonecas --escolha --metodos hibrido_alta --vagas-novos $v; done
# os valores escolhidos vão para categorias.yaml (bloco recomendacao)

# conferência, uma vez, com os parâmetros de categorias.yaml (cortes semestrais por data)
mini-lcm avaliar-recomendacao --categoria bonecas --curva --salvar docs/resultados-recomendacao.md
mini-lcm avaliar-recomendacao --categoria placas-de-video --curva --salvar docs/resultados-recomendacao.md

# protocolo anterior (última avaliação de cada pessoa) e linha de base sem recência
mini-lcm avaliar-recomendacao --categoria bonecas --curva --corte usuario
mini-lcm avaliar-recomendacao --categoria bonecas --curva --sem-recencia
```
Copie para o README e para a seção 10 do guia da fase 2: a tabela de métodos, a
curva e 1 ou 2 exemplos de `perfil` que mostrem a personalização funcionando (ou falhando).
Commit: `git add -A && git commit -m "Resultados da fase 2: avaliação temporal da recomendação" && git push`

## 7. A IA julga todos os produtos das consultas
As consultas ficam em `avaliacao/consultas-escolha.yaml`: 12 (6 de cada categoria), de quatro
tipos (nome, visual, funcional, intenção com filtro de preço), cada uma com o perfil de
quem busca. Use as variantes de embedding escolhidas (`.env` com `EMBEDDER=clip+e5` e
`TEXTO_ITEM=titulo`) e a `GEMINI_API_KEY` preenchida.

```bash
# cria as consultas no gabarito e julga o pool de cada uma (os 10 primeiros de cada modo)
mini-lcm julgar --lote avaliacao/consultas-escolha.yaml --profundidade 10
mini-lcm custos
```
O julgamento é salvo a cada 20 produtos; se for interrompido, rodar de novo continua de
onde parou e não paga de novo pelo que já foi julgado.

## 8. Você rotula uma amostra de 100 (sem ver a nota da IA)
```bash
mini-lcm rotular --lote avaliacao/consultas-escolha.yaml --html avaliacao/rotular-escolha.html --amostra 100
```
A página mostra 100 produtos, agrupados por consulta: 50 sorteados ao acaso (o conjunto
de **calibração**) e 50 sorteados com a mesma quantidade de cada nota da IA (a
**auditoria**). Os dois grupos aparecem misturados, e a nota da IA não aparece.

Abra `avaliacao/rotular-escolha.html` no navegador, leia a rubrica no topo e dê as notas com o
teclado (0 a 3 dá a nota e pula para o próximo; N vai ao próximo sem nota). O progresso
fica salvo no navegador. Ao terminar, clique em **Baixar notas** e importe:
```bash
mini-lcm importar-notas /mnt/c/Users/<usuario>/Downloads/notas-rotulagem.json
```

## 9. Medir a concordância
```bash
mini-lcm concordancia                                       # calibração: decide se o juiz é aprovado
mini-lcm concordancia --origem auditoria --min-pares 20     # auditoria: onde ele erra nas notas raras
```
- **APROVADO:** siga para o passo 11.
- **NÃO APROVADO:** olhe a matriz e o viés. A IA é generosa demais? Confunde
  1 com 2? Faça o passo 10 e, se o problema for de critério, ajuste
  `avaliacao/rubrica.md` (ex.: deixe mais claro o que é "relacionado") e
  rode `mini-lcm julgar --lote avaliacao/consultas-escolha.yaml --profundidade 10` de novo.
  Mudar a rubrica faz a IA rejulgar sozinha; as suas notas continuam valendo.

Depois de ajustar a rubrica, a concordância nas mesmas consultas fica otimista (a
rubrica foi escrita olhando os desacordos delas). Confira no conjunto de conferência,
cujas consultas não guiaram o ajuste:
```bash
mini-lcm julgar --lote avaliacao/consultas-conferencia.yaml --profundidade 10
mini-lcm rotular --lote avaliacao/consultas-conferencia.yaml --html avaliacao/rotular-conferencia.html --amostra 60
mini-lcm importar-notas /mnt/c/Users/<usuario>/Downloads/notas-rotulagem.json
mini-lcm concordancia --lote avaliacao/consultas-conferencia.yaml --min-pares 25
```
Se o intervalo do kappa ficar largo demais para decidir (poucos pares), aumente o
conjunto sorteado ao acaso, sem auditoria, em vez de mudar o critério:
```bash
mini-lcm rotular --lote avaliacao/consultas-conferencia.yaml --html avaliacao/rotular-conferencia.html --amostra 70 --sem-auditoria
mini-lcm concordancia --lote avaliacao/consultas-conferencia.yaml
```

Sem `--amostra`, `rotular --lote` gera uma página com o pool inteiro de cada consulta
(para rotular tudo à mão). Uma consulta avulsa também pode ser rotulada no terminal:
`mini-lcm rotular "boneca de vampira" --categoria bonecas --perfil "colecionadora adulta"`.

## 10. Revisar as discordâncias (passo 4)
```bash
mini-lcm revisar --distancia 2     # primeiro as discordâncias grandes
```
Você vê a nota e a justificativa da IA. Às vezes ela viu algo na foto que
passou batido; às vezes errou. Corrija a sua nota só se ela estava errada.
Depois rode `mini-lcm concordancia` de novo.

## 10b. Escolher o peso da imagem por categoria
```bash
# conjunto de escolha: o peso de maior NDCG@10
mini-lcm avaliar --lote avaliacao/consultas-escolha.yaml --pesos 0,0.1,0.2,0.3,0.4,0.5
# conjunto de conferência: confere uma vez (não entra na escolha)
mini-lcm avaliar --lote avaliacao/consultas-conferencia.yaml --pesos 0,0.1,0.2,0.3,0.4,0.5
```
O peso escolhido vai para `categorias.yaml` (`peso_imagem` de cada categoria) e passa a
ser o padrão de `buscar` e `avaliar`.

## 10c. Testar outro modelo de texto (EmbeddingGemma 2)
O EmbeddingGemma 2 faz texto e imagem num espaço só, mas sem GPU leva cerca de 20 s por
foto (o CLIP leva 0,2 s): indexar as fotos levaria dias. O teste usa o Gemma só no canal
de texto, contra o e5, com o CLIP nas fotos (`EMBEDDER=clip+gemma2`):
```bash
pip install -e ".[gemma]"                           # inclui o torchvision, exigido pelo modelo
python scripts/testar_gemma.py                      # carrega, testa 6 produtos, estima o tempo
EMBEDDER=clip+gemma2 TEXTO_ITEM=titulo mini-lcm indexar --canal texto        # ~1,4 h
EMBEDDER=clip+gemma2 TEXTO_ITEM=titulo mini-lcm sondar "monster high" barbie troll "baby doll" "american girl" --categoria bonecas
EMBEDDER=clip+gemma2 TEXTO_ITEM=titulo mini-lcm sondar "rtx 4060" "rx 7600" "gtx 1650" asus msi --categoria placas-de-video
EMBEDDER=clip+gemma2 TEXTO_ITEM=titulo mini-lcm julgar --lote avaliacao/consultas-escolha.yaml --profundidade 10
EMBEDDER=clip+gemma2 TEXTO_ITEM=titulo mini-lcm julgar --lote avaliacao/consultas-conferencia.yaml --profundidade 10
EMBEDDER=clip+gemma2 TEXTO_ITEM=titulo mini-lcm avaliar --lote avaliacao/consultas-escolha.yaml --pesos 0,0.5
EMBEDDER=clip+gemma2 TEXTO_ITEM=titulo mini-lcm avaliar --lote avaliacao/consultas-conferencia.yaml --pesos 0,0.5
```
O `julgar` só chama a IA para os produtos que o Gemma trouxer ao topo e que ainda não
têm nota.

## 10c-2. EmbeddingGemma 2 também nas fotos (Colab)
Sem GPU, o Gemma leva ~20 s por foto. O notebook `notebooks/gemma_fotos_colab.ipynb` faz
essa parte numa GPU do Google Colab:
1. Abra https://colab.research.google.com, Arquivo → Enviar notebook, escolha o notebook.
2. Ambiente de execução → Alterar o tipo de ambiente de execução → GPU.
3. Rode as células em ordem; na etapa 2, envie `dados/itens.jsonl`.
4. Baixe `embeddinggemma-2__imagem.npz` e coloque em `dados/embeddings/`.

Depois, compare o Gemma sozinho (texto e foto) com o CLIP + Gemma:
```bash
EMBEDDER=gemma2 TEXTO_ITEM=titulo mini-lcm julgar --lote avaliacao/consultas-escolha.yaml --profundidade 10
EMBEDDER=gemma2 TEXTO_ITEM=titulo mini-lcm julgar --lote avaliacao/consultas-conferencia.yaml --profundidade 10
# os dois sistemas contra o MESMO gabarito (o julgar acima acrescenta produtos e muda a régua)
for e in gemma2 clip+gemma2; do for l in consultas-escolha consultas-conferencia; do
  echo "### EMBEDDER=$e · consultas=$l"
  EMBEDDER=$e TEXTO_ITEM=titulo mini-lcm avaliar --lote avaliacao/$l.yaml --pesos 0,0.1,0.2,0.3,0.4,0.5,0.6,0.7,1 --fonte ia
done; done 2>&1 | tee avaliacao/resultados/comparacao-gemma.txt
```

Gráficos da comparação (NDCG@10 por peso da imagem, um por categoria e conjunto de consultas):
```bash
mini-lcm graficos avaliacao/resultados/comparacao-gemma.txt                  # barras no terminal + perguntas de leitura
mini-lcm graficos avaliacao/resultados/comparacao-gemma.txt --metrica recall
pip install -e ".[graficos]"                                      # uma vez, para os PNGs
mini-lcm graficos avaliacao/resultados/comparacao-gemma.txt --png docs/graficos
```
Sem arquivo, direto de um comando: `... | mini-lcm graficos -`.

Dois pesos se distinguem, ou a diferença pode ser acaso das consultas? NDCG de cada consulta
nos dois pesos e intervalo de 95% da diferença (bootstrap pareado), por categoria:
```bash
EMBEDDER=gemma2 TEXTO_ITEM=titulo mini-lcm avaliar --lote avaliacao/consultas-escolha.yaml --fonte ia \
  --pesos 0.7,1 --comparar 0.7,1
```
Intervalo que inclui zero: com estas consultas, os dois pesos empatam.

## 10d. Levar os dados para o Postgres (Supabase)
Tudo roda com arquivos locais em `dados/`. Para usar o Postgres com pgvector sem
reimportar nem recalcular vetores:
```bash
pip install -e ".[postgres]"
# no SQL Editor do Supabase, cole e rode sql/001_schema.sql e depois sql/002_lancamento.sql
# (ou: psql "$DATABASE_URL" -f sql/001_schema.sql -f sql/002_lancamento.sql)
# com DATABASE_URL preenchida no .env:
mini-lcm migrar-para-postgres          # produtos, avaliações, custos e os vetores em uso
mini-lcm status                        # contagens, agora lidas do Postgres
mini-lcm buscar "boneca gótica de cabelo rosa" --categoria bonecas
```
Com `DATABASE_URL` preenchida, todos os comandos usam o Postgres; com ela vazia (ou
comentada com `#`), voltam a usar os arquivos locais.

## 11. Escalar com a IA
Crie mais consultas e deixe só a IA julgar. Use `--limite` para controlar o custo:
```bash
mini-lcm julgar "boneca colecionável dos anos 2010" --categoria bonecas --perfil "colecionadora adulta"
mini-lcm julgar "placa de vídeo silenciosa para edição" --categoria placas-de-video --limite 60
mini-lcm custos                    # quanto custou até agora
```

## 12. Auditar uma amostra do que só a IA julgou
```bash
mini-lcm auditar --amostra 30
mini-lcm concordancia --origem auditoria --min-pares 20
```
Se a concordância da auditoria for bem pior que a da calibração, a IA vai bem
nas consultas que você rotulou e mal nas outras: volte à rubrica.

## 13. Avaliar a busca e preencher o README
```bash
mini-lcm avaliar --fonte humano --salvar docs/resultados-humano.md
mini-lcm avaliar --fonte combinado --salvar docs/resultados-combinado.md
mini-lcm custos
```
Copie para as tabelas de "Resultados" do README: recall@10, MRR e NDCG@10 por
modo; o kappa da calibração e da auditoria; e o custo (embeddings, busca e julgamento).

## 14. Publicar
```bash
git add -A && git commit -m "Resultados da fase 1"
```
Crie o repositório no GitHub (sem README, ele já existe) e siga as
instruções de "push an existing repository". O `.env` e a pasta `dados/` não
sobem (estão no `.gitignore`). O gabarito (`avaliacao/gabarito.json`) sobe, e
é bom que suba: mostra o trabalho de avaliação.

## 15. Fine-tuning do EmbeddingGemma 2: buscas sintéticas
O fine-tuning precisa de pares (busca, produto certo). O Gemini escreve 4 buscas por produto
(nome, visual, funcional, intenção). Decisões em `docs/decisoes.md`.
```bash
mini-lcm sinteticas gerar --simular      # monta os pedidos; 3 prompts de exemplo em dados/sinteticas/pedido-exemplo.txt
mini-lcm sinteticas gerar                # uma chamada por produto, com pausa; Ctrl+C e rodar de novo continua
mini-lcm sinteticas montar               # pares filtrados, sem os parecidos com o gabarito
```
O plano gratuito do Gemini tem limite diário de chamadas (na conta usada, cerca de 90 por dia):
para milhares de produtos, use um modelo aberto na GPU local, pelo Ollama (sem limite e sem
custo por chamada; mesmo prompt e mesmo formato de resposta):
```bash
curl -fsSL https://ollama.com/install.sh | sh    # instala o Ollama (uma vez)
ollama pull gemma3:12b                           # baixa o modelo (~8 GB)
mini-lcm sinteticas gerar --motor ollama         # continua de onde o Gemini parou
```

Com faturamento ativo no Google AI Studio, a API de lotes faz o mesmo pela metade do preço:
`mini-lcm sinteticas enviar`, depois `mini-lcm sinteticas baixar --esperar` (o plano gratuito
recusa lotes com 400 FAILED_PRECONDITION).

Saída: `dados/sinteticas/pares.jsonl` (fora do git), com a busca, o produto no formato do
modelo, o tipo e o conjunto (treino ou acompanhamento). O `montar` mostra uma amostra: leia
antes de treinar.

## 16. Fine-tuning na GPU local
**Preparar a GPU (uma vez).** No WSL, a GPU vem do driver da NVIDIA instalado no Windows;
não se instala driver dentro do Linux. Placas da série RTX 50 (Blackwell) exigem um PyTorch
compilado com CUDA 12.8 ou mais novo.
```bash
nvidia-smi                                   # deve mostrar a placa; se falhar, atualize o driver no Windows
pip install --upgrade torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -e ".[gemma,treino,dev]"
python scripts/conferir_gpu.py               # PyTorch, arquitetura, memória, bf16 e um teste de conta
```
Se o `pip` não achar o PyTorch para a versão do Python da `.venv`, recrie a `.venv` com o
Python 3.12 (`python3.12 -m venv .venv`) e repita.

**Treinar** (precisa de `dados/sinteticas/pares.jsonl`, seção 15):
```bash
mini-lcm treinar --epocas 2 --lote 64        # salva em dados/modelos/gemma-ajustado (fora do git); GPU de 8 GB: --lote 16
```
Mostra o acompanhamento (NDCG@10 e recall@10 das buscas separadas) antes e depois. Se faltar
memória (`CUDA out of memory`), diminua o lote (`--lote 32`, ou 16 numa GPU de 8 GB).

Para registrar cada treino (parâmetros, curva da perda, métricas por época) e comparar treinos
diferentes numa página local:
```bash
mini-lcm treinar --epocas 2 --registro mlflow
mlflow ui                                    # abra http://localhost:5000
```

**Varredura noturna (vários treinos sem supervisão).** Testa as configurações de
`treinos/noite.yaml` uma depois da outra, sem salvar os modelos, e escolhe pelo acompanhamento:
```bash
mini-lcm varredura treinos/noite.yaml --conferir   # GPU, pares, disco e tempo estimado
bash scripts/noite.sh                              # roda em segundo plano; pode fechar o terminal
tail -f dados/varredura/noite-*.log                # acompanhar (Ctrl+C só para de olhar)
```
De manhã, o ranking está em `avaliacao/resultados/varredura-noite-<data>.md` (e no `mlflow ui`).
Se a máquina desligou no meio, rode `bash scripts/noite.sh` de novo: os treinos feitos são pulados.
Depois, treine a vencedora salvando o modelo, com as opções da linha dela, por exemplo:
```bash
mini-lcm treinar --perda cached --lote 64 --taxa 2e-5 --epocas 3 --saida dados/modelos/gemma-v2
```
e siga o passo abaixo com `GEMMA_MODELO=dados/modelos/gemma-v2`.

**Recalcular os vetores com o modelo ajustado e medir com o gabarito.** O transformer é
compartilhado entre texto e imagem: as fotos também precisam ser recalculadas. Os vetores do
modelo ajustado ganham chave própria; os do original continuam guardados.
```bash
export GEMMA_MODELO=dados/modelos/gemma-ajustado
mini-lcm indexar                             # títulos e fotos com o modelo ajustado
mini-lcm julgar --lote avaliacao/consultas-escolha.yaml --profundidade 10
mini-lcm avaliar --lote avaliacao/consultas-escolha.yaml --fonte ia --pesos 0,0.3,0.5,0.7
unset GEMMA_MODELO                           # volta ao modelo original
```

## Se algo der errado
Rode o comando com `-v` (ex.: `mini-lcm -v importar`) e me mande a saída.
