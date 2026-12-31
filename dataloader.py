import tiktoken
from pathlib import Path
from torch.utils.data import DataLoader
from config import GPT_CONFIG, H_PARAMS
from dataset.dataset import GPT2Dataset
from utils import token_ids_to_text

def create_dataloaders(
    train_data: Path,
    val_data: Path,
    max_length: int = GPT_CONFIG["context_length"],
    stride: int = GPT_CONFIG["context_length"],
    batch_size: int = H_PARAMS["batch_size"],
    num_workers: int = 4,
    pin_memory: bool = False
) -> tuple[DataLoader, DataLoader]:
    train_dataset = GPT2Dataset(train_data, max_length, stride)
    val_dataset = GPT2Dataset(val_data, max_length, stride)
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=True,
        persistent_workers=num_workers > 0
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
        persistent_workers=num_workers > 0
    )
    
    return train_loader, val_loader

# test dataloaders

if __name__ == "__main__":
    
    train_path = Path("./dataset/bin/train.bin")
    val_path = Path("./dataset/bin/val.bin")
    
    train_loader, val_loader = create_dataloaders(train_path, val_path)
    
    print(f"Train loader batches: {len(train_loader)}")
    print(f"Val loader batches: {len(val_loader)}")