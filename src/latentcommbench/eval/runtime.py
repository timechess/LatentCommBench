from collections import Counter
from time import perf_counter

import torch


def generation_at(runtime, index=0):
    return [
        dict(agent=e["agent"], tokens=e["tokens"][index],
             finish_reason=e["finish_reasons"][index], max_new_tokens=e["max_new_tokens"])
        for e in runtime.get("generations", [])
    ]


def model_flops(e):
    b, q, d = e["batch"], e["query"], e["hidden"]
    dq, dkv = e["heads"] * e["head_dim"], e["kv_heads"] * e["head_dim"]
    per_layer = (
        2 * b * q * d * (dq + 2 * dkv)
        + 2 * b * q * dq * d
        + 6 * b * q * d * e["intermediate"]
    )
    attention = sum(4 * b * q * k * dq for k in e["keys"])
    return len(e["keys"]) * per_layer + attention + 2 * b * e["logits"] * d * e["vocab"]


class Runtime:
    """Collect small execution events and measure synchronized end-to-end costs.
    
    Args:
        devices (Iterable[str | torch.device]): Device strings or torch.device objects. Only CUDA devices require
            explicit synchronization; CPU-only tests may pass an empty sequence.
    
    Pass the object as the observer when building a manager. Call start immediately
    before a run and finish immediately after it. This collector is mutable and
    not thread-safe. It reports logical payload, estimated dense matrix FLOPs,
    generation counts and allocator memory, not network throughput or total FLOPs."""
    def __init__(self, devices=()):
        self.devices = sorted(
            {torch.device(d) for d in devices if torch.device(d).type == "cuda"},
            key=str,
        )
        self.events = []

    def __call__(self, event):
        self.events.append(event)

    def start(self):
        """Clear prior events, synchronize devices and begin one timed interval.
        
        Records baseline allocated memory and resets CUDA peak-memory counters. Model
        loading should happen before this call so setup is excluded from inference."""
        self.events.clear()
        self.baseline = {}
        for device in self.devices:
            torch.cuda.synchronize(device)
            self.baseline[str(device)] = torch.cuda.memory_allocated(device)
            torch.cuda.reset_peak_memory_stats(device)
        self.started = perf_counter()

    def finish(self):
        """Synchronize devices and aggregate events for the current interval.
        
        Returns:
            result (dict): Millisecond latency, communication bytes, model calls, generated
                tokens, matrix FLOPs estimate, exclusions and per-device memory.
        
        TTFT and exact total FLOPs are left unset. Norms, activation functions, softmax,
        RoPE and sampling are not included in the matrix-operation estimate."""
        for device in self.devices:
            torch.cuda.synchronize(device)
        elapsed = 1000 * (perf_counter() - self.started)
        forwards = [e for e in self.events if e["kind"] == "forward"]
        messages = [e for e in self.events if e["kind"] == "communication"]
        tokens = Counter()
        for event in self.events:
            if event["kind"] == "token":
                tokens[event["agent"]] += event.get("count", 1)
        unaccounted = {"norm", "activation", "softmax", "RoPE", "sampling"}
        for event in self.events:
            unaccounted.update(event.get("unaccounted_ops", []))
        return dict(
            e2e_latency_ms=elapsed,
            ttft_ms=None,
            model_calls=dict(Counter(f"{e['agent']}/{e['phase']}" for e in forwards)),
            generated_tokens=dict(tokens),
            generations=[e for e in self.events if e["kind"] == "generation"],
            latent_steps=sum(e["query"] for e in forwards if e["phase"] == "latent"),
            communication_total_bytes=sum(
                e["communication_payload_bytes"] for e in messages
            ),
            message_peak_bytes=max(
                (e["communication_payload_bytes"] for e in messages), default=0
            ),
            source_payload_bytes=sum(e["source_payload_bytes"] for e in messages),
            transformed_payload_bytes=sum(
                e["transformed_payload_bytes"] for e in messages
            ),
            flops_estimate=sum(model_flops(e) for e in forwards)
            + sum(e.get("flops", 0) for e in self.events),
            flops_total=None,
            flops_coverage="dense decoder and recorded bridge matrix multiplications",
            unaccounted_ops=sorted(unaccounted),
            memory={
                str(d): dict(
                    baseline_allocated_bytes=self.baseline[str(d)],
                    peak_allocated_bytes=torch.cuda.max_memory_allocated(d),
                    peak_reserved_bytes=torch.cuda.max_memory_reserved(d),
                )
                for d in self.devices
            },
        )
