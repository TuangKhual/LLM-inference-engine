import torch
from sampling import SamplingParams

class Request:
    """
    Main important thing is num_computed_tokens. It is how many token_ids
    already have K/V in the cache
    """

    def __init__(self, request_id: str, prompt_ids: list[int], params: SamplingParams):
        self.request_id = request_id
        self.prompt_len = len(prompt_ids)

        # prompt + generated so far
        self.token_ids = list(prompt_ids)
        self.params = params

        self.num_computed_tokens = 0

        # which block contains the KV cache for the request
        self.block_ids: list[int] = []

        # one hash per full block
        self.block_hashes: list[int] = []
        self.num_cached_tokens = 0
        self.logprobs: list[torch.Tensor] = []
        self.finished = False
        self.finish_reason: str | None = None

    @property
    def num_tokens(self):
        return len(self.token_ids)

    @property
    def output_ids(self):
        return self.token_ids[self.prompt_len:]

        