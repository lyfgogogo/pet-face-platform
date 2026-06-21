import sys
print(f"Python版本: {sys.version}")

try:
    import torch
    print(f"PyTorch版本: {torch.__version__}")
    print(f"CUDA可用: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA版本: {torch.version.cuda}")
        print(f"GPU数量: {torch.cuda.device_count()}")
        print(f"GPU名称: {torch.cuda.get_device_name(0)}")
except ImportError:
    print("PyTorch未安装")

try:
    import torchvision
    print(f"torchvision版本: {torchvision.__version__}")
except ImportError:
    print("torchvision未安装")

try:
    import cv2
    print(f"OpenCV版本: {cv2.__version__}")
except ImportError:
    print("OpenCV未安装")

try:
    import numpy
    print(f"NumPy版本: {numpy.__version__}")
except ImportError:
    print("NumPy未安装")

try:
    from PIL import Image
    print("Pillow已安装")
except ImportError:
    print("Pillow未安装")
