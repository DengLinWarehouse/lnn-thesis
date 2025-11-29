import torch
from torchvision import datasets, transforms
import os
import sys

output_file = os.path.join(os.path.dirname(__file__), 'debug_output.txt')

with open(output_file, 'w') as f:
    f.write("Starting Debug...\n")
    f.write(f"PyTorch Version: {torch.__version__}\n")
    f.write(f"CUDA Available: {torch.cuda.is_available()}\n")

    try:
        f.write("Attempting to download MNIST...\n")
        data_dir = os.path.join(os.path.dirname(__file__), 'data')
        os.makedirs(data_dir, exist_ok=True)
        
        transform = transforms.Compose([transforms.ToTensor()])
        # 注意：这里可能会卡住如果需要联网下载
        dataset = datasets.MNIST(data_dir, train=True, download=True, transform=transform)
        f.write(f"MNIST Downloaded. Size: {len(dataset)}\n")
        
        loader = torch.utils.data.DataLoader(dataset, batch_size=10)
        data, target = next(iter(loader))
        f.write(f"Batch Loaded. Data shape: {data.shape}\n")
        f.write("SUCCESS\n")
        
    except Exception as e:
        f.write(f"ERROR: {e}\n")
        import traceback
        traceback.print_exc(file=f)
