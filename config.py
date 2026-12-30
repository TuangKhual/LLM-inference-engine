from dataclasses import dataclass
import torch
import warnings
from dependencies import flash_attn_varlen_func, FLASH_ATTN_AVAILABLE

@dataclass
class Config:
    model: str
    dtype: torch.dtype = torch.bfloat16
    max_model_len: str = 4096 # max prompt + output
    attention_backend: str = "flash_attn"

    block_size: int = 0
    max_num_seqs: int = 128

    #token budget per step
    max_num_batched_tokens: int = 2048
    gpu_memory_ultilization: float = 0.85
    enable_prefix_caching: bool = True
    use_cuda_graphs: bool = True
    seed: int = 0

    def __post_init__(self):
        if self.attention_backend == "flash_attn" and not FLASH_ATTN_AVAILABLE:
            warnings.warn("flash attention not available, default to torch")
            self.attention_backend = "torch"

        if self.block_size == 0:
            if self.attention_backend == "flash_attn":
                self.block_size = 256
            else:
                self.block_size = 16

        if self.attention_backend == "torch":
            self.use_cuda_graphs = False

            