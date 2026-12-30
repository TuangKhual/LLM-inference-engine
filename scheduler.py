from collections import deque

from dataclasses import dataclass
from request import Request

@dataclass
class ScheduledRequest:
    req: Request        # current request
    num_computed: int   # KV before the pass
    num_new: int        # new tokens to process

    @property
    def completes_prompt(self):
        # True means the full prompt is completed
        # False means the prompt will be chunked and written into KV
        return self.num_computed + self.num_new >= self.req.num_tokens

class Scheduler:

    def __init__(self, cfg, kv):
        self.cfg = cfg
        self.kv = kv
        self.waiting = deque()
        self.running = []

    def add(self, req):
        self.waiting.append(req)

    def has_work(self):
        return bool(self.waiting or self.running)

    def schedule(self):
        budget = self.cfg.max_num_batched_tokens

        plan = {}

        # if evict request don't admit a new request
        preempted = False

        i = 0

        while i < len(self.running) and budget > 0:
            req = self.running[i]

            # Sees how many you have to process and if it's less than the budget else budget chunked prefill
            n = min(req.num_tokens - req.num_computed_tokens, budget)

            while not self.kv.allocate(req, n): # doesn't fit
                rm = self.running.pop()
                self.kv.free_request(rm)
                rm.num_computed_tokens = 0
                self.waiting.appendleft(rm)
                budget += plan.pop(rm.request_id, 0)
                preempted = True

                if rm is req:
                    break

            if req not in self.running:
                break

            plan[req.request_id] = n

            budget -= n
            i += 1

        # waiting requests
        while (not preempted and self.waiting and budget > 0 and len(self.running) < self.cfg.max_num_seqs):
            req = self.waiting[0]

            cached = self.kv.find_cached_prefix(req)

            n = min(req.num_tokens - len(cached) * self.cfg.block_size, budget)

            if not self.kv.allocate(req, n, cached):
                break

            self.waiting.popleft()

            req.num_computed_tokens = len(cached) * self.cfg.block_size

            req.num_cached_tokens = max(req.num_cached_tokens, req.num_computed_tokens)
            self.running.append(req)

            plan[req.request_id] = n
            budget -= n

        # take out batch in running order
        batch = []
        for req in self.running:
            if req.request_id in plan:
                batch.append(ScheduledRequest(req, req.num_computed_tokens, plan[req.request_id]))
            req.num_computed_tokens += plan[req.request_id]
        return batch

    def finish(self, req: Request, reason: str) -> None:
        req.finished, req.finish_reason = True, reason
        if req in self.running:
            self.running.remove(req)
        elif req in self.waiting:
            self.waiting.remove(req)
        self.kv.free_request(req)
