"""Confere se o PyTorch enxerga a GPU e se ela serve para o treino.

    python scripts/conferir_gpu.py

GPUs da série RTX 50 (arquitetura Blackwell, sm_120) precisam de um PyTorch compilado com
CUDA 12.8 ou mais novo; com um PyTorch antigo, a GPU aparece, mas as contas falham.
"""

import sys

try:
    import torch
except ImportError:
    sys.exit("PyTorch não instalado. Ver docs/passo-a-passo.md, seção 16.")

print(f"PyTorch {torch.__version__} · CUDA do PyTorch: {torch.version.cuda}")
if not torch.cuda.is_available():
    sys.exit("A GPU não está visível. No WSL, confira `nvidia-smi`; se ele funcionar, o PyTorch "
             "instalado é só de CPU: reinstale com o índice cu128 (passo-a-passo, seção 16).")

nome = torch.cuda.get_device_name(0)
maior, menor = torch.cuda.get_device_capability(0)
memoria = torch.cuda.get_device_properties(0).total_memory / 1024**3
print(f"GPU: {nome} · arquitetura sm_{maior}{menor} · memória: {memoria:.1f} GB")
print(f"Arquiteturas compiladas neste PyTorch: {torch.cuda.get_arch_list()}")
if f"sm_{maior}{menor}" not in torch.cuda.get_arch_list():
    sys.exit(f"Este PyTorch não tem código para sm_{maior}{menor}: reinstale com CUDA 12.8+ (cu128).")
print(f"bf16: {torch.cuda.is_bf16_supported()}")

a = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
torch.cuda.synchronize()
inicio = torch.cuda.Event(enable_timing=True)
fim = torch.cuda.Event(enable_timing=True)
inicio.record()
for _ in range(20):
    a @ a
fim.record()
torch.cuda.synchronize()
tflops = 20 * 2 * 4096**3 / (inicio.elapsed_time(fim) / 1000) / 1e12
print(f"Teste de conta (multiplicação de matrizes em bf16): {tflops:.0f} TFLOPS. Tudo certo para treinar.")
