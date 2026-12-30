
import sys
import importlib.util
import platform
import subprocess

print("=" * 65)
print("DEEP LEARNING ENVIRONMENT CHECK")
print("=" * 65)

print("\nPYTHON")
print("Version:", sys.version)
print("Platform:", platform.platform())
print("Processor:", platform.processor())

packages = [
    "torch",
    "torchvision",
    "transformers",
    "datasets",
    "evaluate",
    "accelerate",
    "sentencepiece",
    "PIL",
    "cv2",
    "sklearn",
]

print("\nPACKAGE AVAILABILITY")

for package in packages:
    available = importlib.util.find_spec(package) is not None
    print(f"{package:15} : {'INSTALLED' if available else 'NOT INSTALLED'}")

print("\nGPU CHECK")

try:
    import torch

    print("PyTorch version:", torch.__version__)
    print("CUDA available:", torch.cuda.is_available())

    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))
    else:
        print("No CUDA GPU detected.")

except Exception as error:
    print("PyTorch check unavailable:", error)

print("\nMEMORY INFORMATION")

try:
    result = subprocess.run(
        ["powershell", "-Command",
         "(Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory"],
        capture_output=True,
        text=True,
        check=True
    )

    memory_bytes = int(result.stdout.strip())
    print("Installed RAM:", round(memory_bytes / (1024 ** 3), 2), "GB")

except Exception as error:
    print("RAM check unavailable:", error)

print("\n" + "=" * 65)
print("ENVIRONMENT CHECK COMPLETED")
print("=" * 65)