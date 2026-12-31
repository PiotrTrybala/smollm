from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset


class GPT2Dataset(Dataset):
    def __init__(self, bin_path: Path, max_length: int, stride: int) -> None:
        if max_length <= 0:
            raise ValueError(f"max_length must be positive, got {max_length}")
        if stride <= 0:
            raise ValueError(f"stride must be positive, got {stride}")

        self.bin_path = Path(bin_path)
        self.max_length = max_length
        self.stride = stride

        file_size = self.bin_path.stat().st_size
        item_size = np.dtype(np.uint16).itemsize
        if file_size % item_size != 0:
            raise ValueError(f"Corrupt binary size {file_size} for uint16: {self.bin_path}")

        self.num_tokens = file_size // item_size
        # Need at least max_length + 1 tokens so the final window has a target token
        if self.num_tokens <= max_length:
            raise ValueError(
                f"Need more than max_length ({max_length}) tokens, got {self.num_tokens}"
            )

        # Valid start offsets satisfy: 0 <= start < num_tokens - max_length
        max_start = self.num_tokens - self.max_length
        self._length = (max_start - 1) // self.stride + 1

        self._data: np.memmap | None = None

    @property
    def data(self) -> np.memmap:
        if self._data is None:
            self._data = np.memmap(self.bin_path, dtype=np.uint16, mode="r")
        return self._data

    def __len__(self) -> int:
        return self._length

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        if idx < 0:
            idx += self._length
        if idx < 0 or idx >= self._length:
            raise IndexError(f"Index {idx} out of range for dataset of length {self._length}")

        start = idx * self.stride
        d = self.data

        inputs = np.array(d[start : start + self.max_length], dtype=np.int64, copy=True)
        targets = np.array(
            d[start + 1 : start + self.max_length + 1], dtype=np.int64, copy=True
        )

        return torch.from_numpy(inputs), torch.from_numpy(targets)
