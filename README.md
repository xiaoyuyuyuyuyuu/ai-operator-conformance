# Attention Bias Semantics Conformance (research prototype)

A small CPU-first, reproducible exploration of an open ONNX operator-design question:
[ONNX #7829](https://github.com/onnx/onnx/issues/7829), adding an optional
pre-softcap additive attention bias. This is an independent proposal test kit,
not an official ONNX operator, a vendor-certified test suite, or a performance
kernel.

## Why this matters

Let (L = QK^T/sqrt(d)), (B) be a finite relative-position bias, and (M)
be a boolean visibility mask. For positive c, define Cap(x) = c tanh(x/c);
for c=0 it is the identity. Current ONNX Attention applies Cap to L, then
adds the additive mask/bias. The experimental operation applies Cap to L+B,
then applies M. Hard exclusion must remain after Cap: saturating a negative
infinite mask would turn it into a finite value and leak probability.

These different operations are not interchangeable. With Q=[1],
K=[-4,0,4], V=[0,1,999], B=[4,2,-4], mask=[true,true,false], c=1 and
scale=1, the two outputs are 0.7239274687 (pre-cap) versus 0.2688095741
(post-cap). For arbitrary Q, even the required log-odds correction for a
fixed relative bias depends on Q, so a single fixed post-cap bias generally
cannot reproduce the pre-cap operation.

## Scope and semantics

* Q, K, V use [batch, heads, sequence, head dimension]; Q heads must be
  a multiple of KV heads. Query heads share KV heads in contiguous groups.
* Finite Q/K/V/bias only. Bias is broadcastable to [B,Hq,Sq,Skv].
* Boolean mask broadcasts to the same shape (true = attend).
* Entirely masked query rows return exact zero probabilities and an output
  vector of zeros; masked-key probabilities are exactly zero.
* softcap = 0 disables saturation; scale defaults to 1/sqrt(D).
* This prototype covers nonempty fixed 4D input shapes, finite inputs,
  explicit masks, standard GEMM and GQA. It does not implement implicit
  causal masks, cache management, training gradients, FP8/FP4, GPU kernels
  or ONNX shape-inference integration. No throughput claim is made.

## Run

Python 3.12 tested. In a clean virtual environment:

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python run_conformance.py --out fresh-conformance
python validate_report.py fresh-conformance/report.json
```

The NumPy-only unit tests are available independently (only numpy required).
The graph experiments use existing standard ONNX opset 24 operators.
They compare the portable graph with an independent scalar float64 oracle
through both ONNX ReferenceEvaluator and ONNX Runtime CPU. The existing
native Attention implementation is compared separately to the post-cap
oracle; unsupported cases are explicitly classified, never counted as passes.

## Continuous conformance

The CPU workflow regenerates results in a fresh directory. The report validator
requires all 52 graph comparisons and all 13 native checks, checks finite
absolute errors against the fixed-suite 3e-6 bound, and verifies the frozen
counterexample. Missing, duplicate, unsupported, or mismatched checks fail CI.
These absolute bounds are specific to this deterministic suite, not a general
ONNX conformance policy.

## Verified initial result

On Linux CPU, Python 3.12.16, NumPy 2.3.5, ONNX 1.24.0,
ONNX Runtime 1.32.0: 13 deterministic inputs, two computation orders, two
graph backends: all 52 graph checks passed. Maximum absolute output
error 2.96e-7 and maximum probability error 1.49e-7 against the oracle.
All 13 native ONNX Runtime CPU post-cap checks passed. This demonstrates the
semantic distinction and a portable fallback, not a runtime defect.

See results/report.json for per-case outcomes and environment.
The three ONNX models and counterexample.npz allow inspection and reproduction.
Native schema inspection found Attention version 25 and no separate
pre-softcap bias input on the locally installed ONNX 1.24.0 package.

## Upstream references

- [Current Attention specification](https://onnx.ai/onnx/operators/onnx__Attention.html)
- [Open proposal #7829](https://github.com/onnx/onnx/issues/7829) (open at the time of reading)
- [ONNX project contribution guide](https://github.com/onnx/onnx/blob/main/CONTRIBUTING.md)

An independent test-kit summary was shared in [ONNX #7829](https://github.com/onnx/onnx/issues/7829#issuecomment-8094028202). No upstream acceptance, merge, or production deployment is claimed.

## License

Apache-2.0 (proposed for this original prototype). See LICENSE.
