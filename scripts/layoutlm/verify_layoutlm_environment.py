
import torch
import transformers
import torchvision

print("=" * 60)
print("LAYOUTLM ENVIRONMENT VERIFICATION")
print("=" * 60)

print("PyTorch:", torch.__version__)
print("Torchvision:", torchvision.__version__)
print("Transformers:", transformers.__version__)

print("CUDA available:", torch.cuda.is_available())
print("Execution device: CPU")

from transformers import LayoutLMv3Processor

print("\nLayoutLMv3Processor import: SUCCESS")
print("\nEnvironment verification completed.")