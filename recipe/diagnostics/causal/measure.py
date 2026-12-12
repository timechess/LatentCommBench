"""Teacher-forced KL between next-token distributions, and the answer-span boundary."""
import torch

MARKERS = ('\\boxed{', 'Answer:')


@torch.no_grad()
def kl_tokens(lm_head, reference, other, *, temperature=.6, chunk=64):
    """KL(p_reference || p_other) per response position, [B, L] in FP32.

    Distributions are softmax(logits / temperature) with no top-p. Position 0 uses the stored
    prefill logits; later positions apply the output head to stored final-norm states in chunks.
    """
    def log_p(logits):
        return torch.log_softmax(logits.float() / temperature, -1)

    def kl(a, b):
        return (a.exp() * (a - b)).sum(-1)

    parts = [kl(log_p(reference.first), log_p(other.first))[:, None]]
    for start in range(0, reference.hidden.shape[1], chunk):
        a = log_p(lm_head(reference.hidden[:, start:start + chunk]))
        b = log_p(lm_head(other.hidden[:, start:start + chunk]))
        parts.append(kl(a, b))
    return torch.cat(parts, 1)


def answer_start(tokenizer, ids):
    """Index of the token holding the last answer marker, or None when the response has none."""
    pieces = [tokenizer.decode([int(t)]) for t in ids]
    text = ''.join(pieces)
    position = max(text.rfind(m) for m in MARKERS)
    if position < 0:
        return None
    end = 0
    for i, piece in enumerate(pieces):
        end += len(piece)
        if end > position:
            return i


def summarize(kl, valid, tokenizer, response):
    """Per question: mean KL over all valid tokens, over the answer span (NaN without a marker), token count."""
    rows = []
    for i in range(len(kl)):
        n = int(valid[i].sum())
        start = answer_start(tokenizer, response[i, :n].tolist())
        rows.append(dict(kl_all=float(kl[i, :n].mean()),
                         kl_ans=float(kl[i, start:n].mean()) if start is not None else float('nan'),
                         tokens=n))
    return rows
