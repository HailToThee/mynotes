# Roofline model

**The roofline model** is a visual performance model that relates a kernel's
achieved floating-point throughput to its **arithmetic intensity**—the number
of floating-point operations performed per byte moved from memory. It was
introduced by Williams, Waterman, and Patterson (2009) to explain why many
kernels cannot reach peak FLOPs even when the arithmetic units are capable of
it.

The model has two roofs: a horizontal line at the processor's peak FLOP/s
(compute-bound) and a sloped line determined by memory bandwidth (memory-bound).
A kernel's attainable performance is the minimum of the two.

## Derivation

Let

- \(F\) be the number of floating-point operations,
- \(M\) be the number of bytes transferred between the processor and memory,
- \(P_{\text{peak}}\) be the peak floating-point throughput (FLOP/s),
- \(B_{\text{peak}}\) be the peak memory bandwidth (bytes/s).

If the kernel were purely compute-limited, its time would be

\[
T_{\text{compute}}=\frac{F}{P_{\text{peak}}}.
\]

If it were purely memory-limited, its time would be

\[
T_{\text{memory}}=\frac{M}{B_{\text{peak}}}.
\]

The two resources work concurrently, so the best achievable time is the larger
of the two:

\[
T=\max\left(\frac{F}{P_{\text{peak}}},\frac{M}{B_{\text{peak}}}\right).
\tag{1}
\]

Achieved performance is \(P=F/T\), so

\[
P
=
\frac{F}{\max\left(F/P_{\text{peak}},M/B_{\text{peak}}\right)}
=
\min\left(P_{\text{peak}},\frac{F}{M}B_{\text{peak}}\right).
\tag{2}
\]

Define the **arithmetic intensity**

\[
I=\frac{F}{M}\quad[\text{FLOP/byte}].
\tag{3}
\]

Then

\[
\boxed{
P=\min\left(P_{\text{peak}},\,I\cdot B_{\text{peak}}\right)
}
\tag{4}
\]

Equation (4) is the roofline. On a log-log plot of \(P\) against \(I\), it is a
horizontal line at \(P_{\text{peak}}\) and a line of slope 1 through the origin,
meeting at the **ridge point**

\[
I^*=\frac{P_{\text{peak}}}{B_{\text{peak}}}.
\tag{5}
\]

For \(I<I^*\), the kernel is **memory-bound**: adding FLOPs without reducing
traffic does not help, and performance is proportional to intensity. For
\(I>I^*\), the kernel is **compute-bound**: reducing traffic does not help, and
performance is capped by the arithmetic units.

<figure>
  <img src="../assets/figures/roofline-plot.svg" alt="Roofline plot with memory-bound and compute-bound regions">
  <figcaption>Figure 1. The roofline model. The sloped roof is set by memory bandwidth; the flat roof is set by peak FLOP/s. The ridge point is \(I^*=P_{\text{peak}}/B_{\text{peak}}\). Schematic after Williams et al. (2009).</figcaption>
</figure>

## Example: square matrix multiplication

For \(C=AB\) with \(N\times N\) matrices, the FLOP count is

\[
F=2N^3
\]

(one multiply and one add per inner-product term). If each of the three
matrices is read once and the output is written once, the traffic is

\[
M\approx 4N^2\cdot s
\]

bytes, where \(s\) is the bytes per element (4 for FP32). The arithmetic
intensity of the idealised algorithm is therefore

\[
I\approx\frac{2N^3}{4N^2s}=\frac{N}{2s}.
\tag{6}
\]

For \(N=4096\) and FP32, \(I\approx512\) FLOP/byte. A data-centre GPU might
have \(P_{\text{peak}}\approx 20\) TFLOP/s (FP32) and
\(B_{\text{peak}}\approx 1.5\) TB/s, giving a ridge point of about
\(13\) FLOP/byte. The idealised GEMM is far to the right of the ridge and is
compute-bound.

The naive implementation does not achieve the idealised traffic. If every
thread reloads its operands from global memory, the intensity is \(O(1)\) and
the kernel is memory-bound. Tiling is the transformation that raises the
intensity by reusing each loaded element from shared memory or registers. The
roofline explains why tiling matters: it moves the operating point to the right,
toward the compute roof.

## A worked kernel example

Consider a simple elementwise kernel \(y_i=a x_i+b\). It performs one multiply
and one add per element, so \(F=2N\). It reads \(x\), reads \(a,b\) (negligible),
and writes \(y\), so \(M\approx 8N\) bytes for FP32. The intensity is

\[
I=\frac{2N}{8N}=0.25\ \text{FLOP/byte}.
\]

This is far below the ridge point, so the kernel is memory-bound. Its
attainable performance is \(0.25B_{\text{peak}}\), not \(P_{\text{peak}}\). No
amount of instruction-level optimisation can change that; only reducing bytes
(e.g. fusing operations, using lower precision, or avoiding a write) can.

## Extensions

- **Cache-aware roofline:** a kernel may have multiple memory levels with
  different bandwidths. The roofline becomes a set of slopes, one per level,
  with the highest level (registers/shared memory) on the left and DRAM on the
  right.
- **Instruction roofline:** adds ceilings for instruction issue, special
  function units, and tensor cores.
- **Performance portability:** the same kernel can sit at different points on
  different hardware because \(P_{\text{peak}}\), \(B_{\text{peak}}\), and the
  cache hierarchy change.

## Limitations

The roofline is an upper bound, not a prediction. It ignores:

- latency and insufficient parallelism,
- cache misses and non-coalesced access,
- instruction mix and dependency stalls,
- the cost of synchronization,
- the difference between theoretical and achievable peak bandwidth.

A kernel below the roofline may be limited by any of these. The model is most
useful for identifying whether the **first-order** limit is compute or memory,
and therefore which optimisation direction is worth pursuing.

## See also

- [GPU architecture](gpu-architecture.md)
- [Wikipedia: Roofline model](https://en.wikipedia.org/wiki/Roofline_model)

## References

1. Williams, S., Waterman, A., & Patterson, D. (2009). *Roofline: An Insightful
   Visual Performance Model for Multicore Architectures.* Communications of the
   ACM, 52(4), 65–76.
2. NVIDIA (2024). *CUDA C++ Best Practices Guide.*
3. Ofenbeck, G., Steinmann, R., Caparros, V., Spampinato, D. G., & Püschel, M.
   (2014). *Applying the Roofline Model.* ISPASS.
