"""fast.py - record a fixed-shape piece of GPU work once and replay it (CUDA graphs).

Per decision the policy issues a few hundred small kernels; issuing them from Python costs far more than running them.  A
recorded graph replays all of them with one call.  The function must read its inputs from, and write its results into,
tensors that exist before the recording and keep their addresses (parameters updated in place by the optimiser are fine);
it must not synchronise with the host or create data-dependent shapes.  Random sampling stays random across replays."""
import torch


class Recorded:
    def __init__(self, fn, state=(), enabled=True, warmup=2):
        """state: tensors that fn both reads and overwrites (restored after the warm-up calls).  warmup=0: the caller has
        already run fn once itself (for work whose repetition would change the result, such as an optimiser step)."""
        self.fn, self.state, self.graph, self.warmup = fn, tuple(state), None, warmup
        self.enabled = bool(enabled) and torch.cuda.is_available()

    def __call__(self):
        if not self.enabled:
            self.fn()
            return
        if self.graph is None:
            if self.warmup:
                keep = [s.clone() for s in self.state]
                side = torch.cuda.Stream()
                torch.cuda.synchronize()
                with torch.cuda.stream(side):                    # warm-up: lazy initialisation must not end up in the graph
                    for _ in range(self.warmup):
                        self.fn()
                torch.cuda.synchronize()
                for s, k in zip(self.state, keep):
                    s.copy_(k)
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                self.fn()
            self.graph = g
        self.graph.replay()


def no_cache_autocast():
    """bf16 autocast for recorded work: the weight-cast cache must not outlive one replay."""
    return torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False)
