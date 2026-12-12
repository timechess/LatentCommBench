from torch import nn


class Bridge(nn.Module):
    """Transform a communication payload without scheduling model execution.
    
    The base implementation is an identity relay. Subclasses register learnable
    parameters and persistent buffers here, never the sender/receiver modules.
    ``forward`` receives agents as context so receiver-side fusion can read the
    receiver's local cache. Sender information must come through the Message.
    
    ``placement`` defines accounting: ``sender`` charges the transformed payload;
    ``receiver`` charges the incoming payload. It does not move computation to a
    remote host. Return matrix-operation estimates in ``Message.info['cost']``.
    Only per-example temporary state should be cleared by ``reset``."""
    placement = "sender"

    def forward(self, message, *, sender, receiver):
        """Return the transformed message; the default is identity.
        
        Args:
            message (Message): Explicit sender payload, treated as read-only.
            sender (Agent): Sender context, not a module to register on the bridge.
            receiver (Agent): Destination context, including any local cache to fuse.
        
        Returns:
            result (Message): Payload in the receiver's representation, with masks and cost
                metadata where appropriate. Preserve gradients during training."""
        return message

    def reset(self):
        """Release per-example scratch state while retaining parameters and buffers.
        
        The identity bridge has no scratch state. Stateful subclasses override this
        hook; Manager invokes it before and after each run, including failures."""
        pass
