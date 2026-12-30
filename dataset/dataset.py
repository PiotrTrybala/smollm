import torch
import numpy as np
from pathlib import Path
from torch.utils.data import Dataset

class GPT2Dataset(Dataset):
    
    def __init__(self, bin_path: Path, max_length: int, stride: int) -> None:
        self.bin_path = Path(bin_path)
        self.max_length = max_length
        self.stride = stride

        file_size = self.bin_path.stat().st_size
        item_size = np.dtype(np.uint16).itemsize
        if file_size % item_size != 0:
            raise ValueError(f"Corrupt binary size {file_size} for uint16: {self.bin_path}")

        self.num_tokens = file_size // item_size
        if self.num_tokens <= max_length:
            raise ValueError(
                f"Need more than max_length ({max_length}) tokens, got {self.num_tokens}"
            )

        self._data: np.memmap | None = None
        
    @property
    def data(self) -> np.memmap:
        if self._data is None:
            self._data = np.memmap(self.bin_path, dtype=np.uint16, mode="r")
        return self._data
    
    def __len__(self) -> int:
        return self.num_tokens - self.max_length
    
    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        d = self.data
        
        inputs = np.array(d[idx : idx + self.max_length], dtype=np.int64, copy=True)
        targets = np.array(d[idx + 1 : idx + self.max_length + 1], dtype=np.int64, copy=True)
        
        return torch.from_numpy(inputs), torch.from_numpy(targets)
        