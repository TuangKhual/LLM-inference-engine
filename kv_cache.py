from collections import OrderedDict

class KVCacheManager:

    def __init__(self, num_blocks, block_size, enable_caching):
        self.block_size = block_size
        self.enable_caching = enable_caching

        self.ref_count = [0] * num_blocks

        self.block_hash : list[int | None] = [None] * num_blocks

        # ordered dict is double linked list so it can pop from anywhere at O(1)

        #LRU queue, list of unused blocks
        self.free : OrderedDict[int, None] = OrderedDict((i, None) for i in range(1, num_blocks))

        # where the kv data is
        self.hash_to_block: dict[int, int] = {}

    @property
    def num_free(self):
        return len(self.free)

    def _update_hashes(self, req):
        block_size = self.block_size
        while len(req.block_hashes) < req.num_tokens // block_size:
            i = len(req.block_hashes)
            if (req.block_hashes):
                parent = req.block_hashes[-1]
            else:
                parent = None
            req.block_hashes.append( hash((parent, tuple(req.token_ids[i* block_size: (i + 1) * block_size]))) )

    def find_cached_prefix(self, req):

        if not self.enable_caching:
            return []

        self._update_hashes(req)

        max_blocks = (req.num_tokens - 1) // self.block_size

        hits = []
        for hash in req.block_hashes[:max_blocks]:
            b = self.hash_to_block.get(hash)
            if b is None:
                break
            hits.append(b)

        return hits

    def allocate(self, req, num_new_tokens, cached=()):

        total = req.num_computed_tokens + len(cached) * self.block_size + num_new_tokens

        total_needed_blocks = -(-total // self.block_size) # ceiling divison
        need = total_needed_blocks - len(req.block_ids) - len(cached)
        reclaim = sum(1 for b in cached if self.ref_count[b] == 0)

        if need + reclaim > self.num_free:
            return False

        # claim the cached blocks
        for b in cached:
            if self.ref_count[b] == 0:
                del self.free[b]

            self.ref_count[b] += 1
            req.block_ids.append(b)

        for _ in range(max(need, 0)):
            b, _ = self.free.popitem(last=False) # pops the first item

            if self.block_hash[b] is not None:
                self.hash_to_block.pop(self.block_hash[b], None)
                self.block_hash[b] = None

            self.ref_count[b] = 1
            req.block_ids.append(b)

        self._register_full_blocks(req, total)
        return True

    def _register_full_blocks(self, req, num_tokens):
        if not self.enable_caching:
            return

        self._update_hashes(req)

        for i in range(min(num_tokens, req.num_tokens) // self.block_size):
            b, h = req.block_ids[i], req.block_hashes[i]

            if self.block_hash[b] is None:
                self.block_hash[b] = h
                self.hash_to_block.setdefault(h, b)

    def free_request(self, req):
        for b in reversed(req.block_ids):
            self.ref_count[b] -= 1
            if self.ref_count[b] == 0:
                self.free[b] = None
        req.block_ids = []

        