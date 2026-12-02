"""Validation level L3: how far a converted model's output is from the source model's.

Pure logic. The forward passes themselves live in compat/forward.py; this module only
compares two output tensors (or plain number sequences) and turns the numbers into a verdict.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable

# Thresholds on the relative L2 error of the raw model output (one forward pass, fixed inputs),
# measured with tests/forward_real.py (26.11.2026, same model run twice gives exactly 0):
#   healthy INT8 ConvRot           FLUX.2 Klein 9B 0.13-0.14   Anima 0.01-0.04
#   all Linear layers INT8, no rotation    Klein 0.20-0.27     Anima 0.08-0.32
#   stock fp8_e4m3fn weight cast           Klein 0.28-0.50     Anima 0.06-0.22
#   layout bugs (Q/K swapped, two blocks exchanged)  Klein 0.71-0.85, Anima block swap 0.53-0.78
# Error levels differ per family (W8A8 compounds over depth), so OK leaves Klein a 1.4x margin
# and BROKEN sits below every layout bug measured.
OK_REL_ERROR = 0.20
BROKEN_REL_ERROR = 0.50
# Direction matters more than magnitude for a denoiser; layout bugs measured at cosine <= 0.87.
BROKEN_COSINE = 0.90

OK, SUSPICIOUS, BROKEN = "ok", "suspicious", "broken"


@dataclass(frozen=True)
class Result:
    rel_error: float          # ||b - a|| / ||a||
    cosine: float             # cos(a, b) over all elements
    has_nan: bool             # candidate output has NaN or Inf
    ref_has_nan: bool         # reference output has NaN or Inf: the comparison means nothing
    max_abs_error: float
    numel: int
    verdict: str

    @property
    def ok(self) -> bool:
        return self.verdict == OK

    def lines(self) -> list[str]:
        out = [f"Verdict: {self.verdict.upper()}",
               f"  relative L2 error {_num(self.rel_error)} (ok <= {OK_REL_ERROR:.2f}, broken > {BROKEN_REL_ERROR:.2f})",
               f"  cosine similarity {_num(self.cosine, 5)} (broken < {BROKEN_COSINE:.2f})",
               f"  max abs error {_num(self.max_abs_error)} over {self.numel} values",
               f"  NaN/Inf in candidate: {'yes' if self.has_nan else 'no'}"]
        out.append("  " + advice(self))
        return out


def _num(x: float, digits: int = 4) -> str:
    return "n/a" if math.isnan(x) else f"{x:.{digits}f}"


def advice(r: Result) -> str:
    if r.ref_has_nan:
        return ("The reference model itself produced NaN/Inf, so nothing can be concluded. "
                "Check the reference model with a normal generation first.")
    if r.has_nan:
        return ("The candidate produced NaN/Inf: it will generate black or noise images. "
                "Reconvert from the full-precision source, or keep more layers in BF16.")
    if r.verdict == BROKEN:
        return ("The candidate computes something different from the reference. Do not use it: "
                "check that both inputs are the same model, then reconvert keeping embedders and "
                "final layers in BF16.")
    if r.verdict == SUSPICIOUS:
        return ("The error is higher than a healthy INT8/FP8 conversion gives. "
                "Compare a short generation against the reference before relying on it.")
    return "The candidate matches the reference within normal quantization error."


def judge(rel_error: float, cosine: float, has_nan: bool, ref_has_nan: bool = False) -> str:
    if ref_has_nan or has_nan or math.isnan(rel_error) or math.isnan(cosine):
        return BROKEN
    if rel_error > BROKEN_REL_ERROR or cosine < BROKEN_COSINE:
        return BROKEN
    if rel_error > OK_REL_ERROR:
        return SUSPICIOUS
    return OK


def _stats_torch(a, b) -> tuple[float, float, float, float, float, bool, bool, int]:
    import torch
    a = a.detach().reshape(-1).to("cpu", torch.float64)
    b = b.detach().reshape(-1).to("cpu", torch.float64)
    bad_a = not bool(torch.isfinite(a).all())
    bad_b = not bool(torch.isfinite(b).all())
    fin = torch.isfinite(a) & torch.isfinite(b)
    a, b = a[fin], b[fin]
    d = b - a
    max_abs = float(d.abs().max()) if d.numel() else 0.0
    return float(a @ a), float(b @ b), float(a @ b), float(d @ d), max_abs, bad_a, bad_b, int(fin.numel())


def _stats_seq(a: Iterable[float], b: Iterable[float]) -> tuple[float, float, float, float, float, bool, bool, int]:
    aa = bb = ab = dd = mx = 0.0
    bad_a = bad_b = False
    n = 0
    for x, y in zip(a, b, strict=True):
        n += 1
        x, y = float(x), float(y)
        fx, fy = math.isfinite(x), math.isfinite(y)
        bad_a |= not fx
        bad_b |= not fy
        if not (fx and fy):
            continue
        aa += x * x
        bb += y * y
        ab += x * y
        dd += (y - x) ** 2
        mx = max(mx, abs(y - x))
    return aa, bb, ab, dd, mx, bad_a, bad_b, n


def _is_tensor(x) -> bool:
    return hasattr(x, "detach") and hasattr(x, "reshape")


def compare(a, b) -> Result:
    """Compare reference output `a` with candidate output `b` (tensors or flat number sequences)."""
    if _is_tensor(a) and _is_tensor(b):
        if tuple(a.shape) != tuple(b.shape):
            raise ValueError(f"Outputs have different shapes {tuple(a.shape)} and {tuple(b.shape)}: "
                             "the two models are not the same architecture. Compare a conversion with its own source.")
        aa, bb, ab, dd, mx, bad_a, bad_b, n = _stats_torch(a, b)
    else:
        a, b = list(a), list(b)
        if len(a) != len(b):
            raise ValueError(f"Outputs have different lengths {len(a)} and {len(b)}: compare a conversion with its own source.")
        aa, bb, ab, dd, mx, bad_a, bad_b, n = _stats_seq(a, b)
    na, nb = math.sqrt(aa), math.sqrt(bb)
    if na > 0:
        rel = math.sqrt(dd) / na
    else:
        rel = 0.0 if dd == 0 else math.inf
    if na > 0 and nb > 0:
        cos = max(-1.0, min(1.0, ab / (na * nb)))
    else:
        cos = 1.0 if na == nb else 0.0
    return Result(rel_error=rel, cosine=cos, has_nan=bad_b, ref_has_nan=bad_a, max_abs_error=mx,
                  numel=n, verdict=judge(rel, cos, bad_b, bad_a))
