from dataclasses import dataclass

@dataclass
class SamplingParams:
    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = -1          # -1 means off
    max_tokens: int = 64
    ignore_eos: bool = False # normally stop gen on eos token
