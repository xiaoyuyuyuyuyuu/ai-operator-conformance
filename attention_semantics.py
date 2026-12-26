"""Experimental pre-softcap attention bias (not an adopted ONNX operator)."""
import math
import numpy as np


def _validate(q, k, v, bias, mask, cap, scale):
    q, k, v = (np.asarray(x) for x in (q, k, v))
    if any(x.ndim != 4 or not np.issubdtype(x.dtype, np.floating) for x in (q, k, v)):
        raise ValueError("Q, K, V must be floating-point [B,H,S,D] arrays")
    b, h, s, d = q.shape
    bk, hk, t, dk = k.shape
    if min(b, h, s, d, hk, t, v.shape[-1]) <= 0:
        raise ValueError("empty dimensions are outside this prototype's scope")
    if b != bk or d != dk or v.shape[:3] != (b, hk, t) or h % hk:
        raise ValueError("incompatible B,H,S,D dimensions or GQA ratio")
    if any(not np.isfinite(x).all() for x in (q, k, v)):
        raise ValueError("prototype accepts finite Q/K/V only")
    if not np.isfinite(cap) or cap < 0:
        raise ValueError("softcap must be finite and nonnegative")
    scale = 1 / math.sqrt(d) if scale is None else float(scale)
    if scale <= 0 or not np.isfinite(scale):
        raise ValueError("scale must be finite and positive")
    shape = (b, h, s, t)
    bias = np.broadcast_to(np.asarray(0. if bias is None else bias, dtype=np.float64), shape)
    if not np.isfinite(bias).all():
        raise ValueError("pre-softcap bias must be finite; encode exclusion as a mask")
    mask = np.asarray(True if mask is None else mask)
    if mask.dtype != np.bool_:
        raise ValueError("mask must be boolean (True = attend)")
    return q, k, v, bias, np.broadcast_to(mask, shape), scale


def attention(q, k, v, *, bias=None, mask=None, softcap=0., scale=None, order="pre"):
    """Return (output, probabilities), float64 oracle.

    order='pre' implements the proposal: cap(scale*QK + bias), then mask.
    order='post' implements the current post-softcap additive-bias ordering.
    No cache, dropout, or implicit causal alignment; pass an explicit boolean mask.
    """
    if order not in {"pre", "post"}:
        raise ValueError("order must be pre or post")
    q, k, v, bias, mask, scale = _validate(q, k, v, bias, mask, softcap, scale)
    heads = np.arange(q.shape[1]) // (q.shape[1] // k.shape[1])
    q, k, v = (np.asarray(a, dtype=np.float64) for a in (q, k[:, heads], v[:, heads]))
    if not np.isfinite(score := (q @ k.swapaxes(-1, -2)) * scale).all():
        raise OverflowError("unrepresentable float64 score")
    logits = score + bias if order == "pre" else score
    if softcap:
        logits = softcap * np.tanh(logits / softcap)
    if order == "post":
        logits = logits + bias
    if not np.isfinite(logits).all():
        raise OverflowError("unrepresentable float64 logits")
    active = np.any(mask, axis=-1, keepdims=True)
    masked = np.where(mask, logits, -np.inf)
    peak = np.max(masked, axis=-1, keepdims=True)
    peak = np.where(active, peak, 0.)
    weights = np.exp(masked - peak)
    denominator = weights.sum(axis=-1, keepdims=True)
    probs = np.divide(weights, denominator, out=np.zeros_like(weights), where=denominator > 0)
    return probs @ v, probs


def scalar_oracle(q, k, v, *, bias=None, mask=None, softcap=0., scale=None, order="pre"):
    """Independent loop implementation, using math.fsum and scalar math.tanh."""
    if order not in {"pre", "post"}:
        raise ValueError("order must be pre or post")
    q, k, v, bias, mask, scale = _validate(q, k, v, bias, mask, softcap, scale)
    b, h, s, d = q.shape
    t, dv = k.shape[2], v.shape[-1]
    out, p = np.zeros((b,h,s,dv)), np.zeros((b,h,s,t))
    for n in range(b):
        for hh in range(h):
            kvh = hh // (h // k.shape[1])
            for i in range(s):
                js = [j for j in range(t) if mask[n,hh,i,j]]
                if not js:
                    continue
                z = []
                for j in js:
                    a = scale * math.fsum(float(q[n,hh,i,x])*float(k[n,kvh,j,x]) for x in range(d))
                    if order == "pre":
                        a += float(bias[n,hh,i,j])
                    if softcap:
                        a = softcap * math.tanh(a / softcap)
                    if order == "post":
                        a += float(bias[n,hh,i,j])
                    z.append(a)
                m = max(z)
                w = [math.exp(a-m) for a in z]
                total = math.fsum(w)
                for j, wj in zip(js,w):
                    p[n,hh,i,j] = wj / total
                for x in range(dv):
                    out[n,hh,i,x] = math.fsum(float(p[n,hh,i,j])*float(v[n,kvh,j,x]) for j in js)
    return out, p
