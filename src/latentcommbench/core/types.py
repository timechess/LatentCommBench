from dataclasses import dataclass, field
from typing import Any

from torch import Tensor


@dataclass
class Task:
    """Model-visible input for one independent example.
    
    Attributes:
        id (str): Stable, globally unique identifier used by resume and scoring.
        inputs (dict[str, Any]): Question, choices, instruction and optional per-agent
            contexts. Never place reference answers or hidden code tests here.
    
    The evaluator keeps supervision in ``Example.target``. A manager may receive
    one Task or a list of Tasks when it explicitly supports batching."""
    id: str
    inputs: dict[str, Any]


@dataclass
class Message:
    """Explicit payload crossing a logical agent-to-agent boundary.
    
    Attributes:
        tensors (dict[str, Tensor]): All transmitted numerical state. KV entries use
            ``key.i`` / ``value.i`` with shape [batch, kv_heads, tokens, head_dim].
            Embedding prefixes use ``embeds`` with shape [batch, tokens, hidden].
            Padding masks and token IDs are payload too.
        text (str | list[str]): UTF-8 text, or one string per batch row.
        info (dict[str, Any]): Small metadata such as mappings, positions and cost
            estimates. Do not hide tensors, caches or mutable agent state here.
    
    Construction does not clone or detach tensors. Treat payloads as read-only;
    views may share storage with the sender and may carry an autograd graph."""
    tensors: dict[str, Tensor] = field(default_factory=dict)
    text: str | list[str] = ""
    info: dict[str, Any] = field(default_factory=dict)

    @property
    def nbytes(self):
        """Payload metric: tensor bytes plus UTF-8 text bytes, excluding transport overhead."""
        texts = self.text if isinstance(self.text, list) else [self.text]
        return sum(t.numel() * t.element_size() for t in self.tensors.values()) + sum(
            len(text.encode()) for text in texts
        )

    def to(self, device):
        """Return a message with tensors moved to the requested device.
        
        Text and metadata are reused, not deep-copied. Tensor dtype and autograd
        connectivity are preserved; a move to the same device may share storage.
        
        Args:
            device (str | torch.device): Device accepted by ``torch.Tensor.to``.
        
        Returns:
            result (Message): The relocated payload; this object is not modified."""
        return Message(
            {k: v.to(device) for k, v in self.tensors.items()}, self.text, self.info
        )
