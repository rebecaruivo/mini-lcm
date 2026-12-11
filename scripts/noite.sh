#!/usr/bin/env bash
# Roda uma varredura do fine-tuning sem supervisão e deixa o terminal livre.
#   bash scripts/noite.sh                      # treinos/noite.yaml
#   bash scripts/noite.sh treinos/outra.yaml
#
# - Confere GPU, pares, disco e tempo antes de começar (o erro aparece agora, não de madrugada).
# - nohup: continua se o terminal ou a sessão SSH fechar.
# - systemd-inhibit (se existir): impede o computador de suspender enquanto roda.
# - Log com data em dados/varredura/; relatório em avaliacao/resultados/ ao terminar.
# - Interrompido? Rode de novo: os treinos já feitos são pulados.
set -euo pipefail
cd "$(dirname "$0")/.."
CONFIG="${1:-treinos/noite.yaml}"
mkdir -p dados/varredura

CONFERENCIA="$(mini-lcm varredura "$CONFIG" --conferir 2>&1)" || true
echo "$CONFERENCIA"
if ! grep -q "Pronto para começar" <<<"$CONFERENCIA"; then
  echo "Corrija os problemas acima antes de começar."
  exit 1
fi

LOG="dados/varredura/noite-$(date +%Y%m%d-%H%M).log"
INIBIR=()
if command -v systemd-inhibit >/dev/null 2>&1; then
  INIBIR=(systemd-inhibit --what=sleep:idle --who=mini-lcm --why="varredura do fine-tuning")
fi
nohup "${INIBIR[@]}" mini-lcm varredura "$CONFIG" >"$LOG" 2>&1 &
echo "Varredura iniciada (processo $!)."
echo "Acompanhar: tail -f $LOG     ·     curvas: mlflow ui     ·     GPU: nvidia-smi"
