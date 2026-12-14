# GPU architecture

**A graphics processing unit (GPU)** is a many-core processor designed for
throughput rather than single-thread latency. A CPU spends most of its area on
large caches, branch prediction, and out-of-order execution to make one thread
fast. A GPU spends most of its area on many simple arithmetic lanes and hides
memory latency by switching between thousands of resident threads.

This article describes the execution and memory hierarchy that a CUDA
programmer must reason about: warps and SMs, registers and shared memory,
coalesced global access, and shared-memory bank conflicts.

## Host and device

A CUDA program has two parts:

- The **host** (CPU) allocates memory, launches kernels, and synchronises.
- The **device** (GPU) executes kernels.

The two are connected by PCIe (or NVLink on high-end systems). Data is copied
between host memory and device global memory, usually with direct memory access
(DMA) so that the CPU is not involved byte by byte. A kernel launch is
asynchronous: the host can enqueue more work while the device runs.

The cost of a host-device transfer is often large relative to the computation,
so kernels should do enough work per byte transferred. This is the same
arithmetic-intensity argument as the [roofline model](roofline-model.md).

## SIMT execution

CUDA uses **single instruction, multiple threads (SIMT)**. The programmer writes
scalar code for one thread; the hardware groups threads into **warps** of 32 and
executes one instruction for the whole warp at a time.

```
grid
└── block (e.g. 256 threads)
    ├── warp 0  (threads 0–31)
    ├── warp 1  (threads 32–63)
    └── ...
```

If threads in a warp diverge (take different branches), the warp executes each
path serially with the other lanes masked. Divergence therefore wastes
throughput. Coherent branches and contiguous indexing are important.

<figure>
  <img src="../assets/figures/gpu-architecture.svg" alt="CUDA thread hierarchy, streaming multiprocessor, and memory hierarchy">
  <figcaption>Figure 1. The CUDA thread hierarchy (grid → block → warp → thread), a representative SM, and the memory hierarchy. Schematic after the CUDA programming model.</figcaption>
</figure>

Each thread has a unique index built from `threadIdx`, `blockIdx`, and
`blockDim`:

```cpp
int tx = threadIdx.x;
int ty = threadIdx.y;
int bx = blockIdx.x;
int by = blockIdx.y;
int col = bx * blockDim.x + tx;
int row = by * blockDim.y + ty;
```

## Streaming multiprocessors

A block is scheduled on one **streaming multiprocessor (SM)**. An SM contains
many execution units and a register file. Representative numbers for a modern
data-centre GPU are:

| Resource | Representative size |
|---|---|
| FP32 cores | 64 per SM |
| FP64 cores | 32 per SM |
| INT32 cores | 64 per SM |
| Tensor cores | 4–8 per SM |
| Registers | 65,536 per SM |
| L1 / shared memory | 128–256 KB per SM, configurable |

These numbers are architecture-specific; the important point is the ratio:
thousands of threads share a limited register file and a small on-chip memory.
Occupancy is the number of resident warps divided by the maximum supported. It
is limited by registers per thread, shared memory per block, and the number of
blocks per SM. Higher occupancy helps hide latency, but it is not the only goal:
a kernel with high instruction-level parallelism can saturate the machine at
lower occupancy.

## Memory hierarchy

From fastest and smallest to slowest and largest:

| Level | Scope | Typical latency | Notes |
|---|---|---|---|
| Registers | thread | ~1 cycle | private; fastest |
| Shared memory | block | ~20–30 cycles | explicitly managed; banked |
| L1 cache | SM | ~30 cycles | often combined with shared memory |
| L2 cache | device | ~200 cycles | shared by all SMs |
| Global memory | device | ~400–800 cycles | large, high bandwidth |
| Host memory | system | much higher | over PCIe/NVLink |

Global memory is large but its latency is hundreds of cycles. The SM hides
that latency by keeping many warps resident: while one warp waits for a load,
another warp issues arithmetic. This is why coalesced access and data reuse
matter more than raw instruction count.

## Coalescing

A warp's global-memory request is serviced in 32-byte sectors. If the 32
threads access 32 consecutive 4-byte words, the warp covers 128 contiguous
bytes—four sectors, or one 128-byte cache line—and the request is satisfied
efficiently. If the addresses are strided, each thread may touch a different
line, and the warp issues many transactions for the same amount of useful data.

```
coalesced:   thread i -> address base + 4*i      (1 transaction per 128 B)
strided:     thread i -> address base + 128*i    (32 transactions)
```

The same principle applies to writes. A transposed access pattern in a matrix
kernel can therefore turn a compute-bound kernel into a memory-bound one.

## Shared memory and bank conflicts

Shared memory is divided into 32 **banks**, each 4 bytes wide. A 32-bit word at
byte address \(a\) lives in bank

\[
\operatorname{bank}(a)=\left\lfloor\frac{a}{4}\right\rfloor\bmod 32.
\tag{1}
\]

A warp can service one word per bank per cycle. If two threads in the same warp
access **different words in the same bank**, the accesses serialise: this is a
**bank conflict**. If they access the **same word**, the hardware broadcasts it
in one cycle and there is no conflict.

For a two-dimensional array `smem[row][col]` with row stride \(W\), the bank of
element \((r,c)\) is

\[
\operatorname{bank}(r,c)
=
(rW+c)\bmod 32.
\]

If \(W=32\), then all elements in a column have the same bank:

\[
\operatorname{bank}(r,c)=c\bmod 32
\quad\text{for every }r.
\]

A warp that reads a column therefore hits one bank 32 times: a 32-way
conflict. Padding the row stride to \(W=33\) changes the bank to
\((33r+c)\bmod 32=(r+c)\bmod 32\), so the column accesses spread across banks.

```
W = 32:  bank(r, c) = c            -> column conflict
W = 33:  bank(r, c) = (r + c) mod 32 -> conflict-free column access
```

Accesses wider than 32 bits (e.g. `double` or `float2`) occupy two banks and
can create 2-way conflicts even when the 32-bit pattern would be conflict-free.
The same idea—padding or swizzling—is used in tensor-core layouts.

## Tiling and data reuse

A naive matrix multiplication

\[
C_{ij}=\sum_{k=1}^{K}A_{ik}B_{kj}
\]

loads \(A_{ik}\) and \(B_{kj}\) from global memory for every output element.
For \(N\times N\) matrices, that is \(O(N^3)\) global loads for \(O(N^3)\)
FLOPs, so the arithmetic intensity is \(O(1)\) FLOP/byte and the kernel is
memory-bound.

Tiling changes the ratio. A block loads a \(T\times T\) tile of \(A\) and a
\(T\times T\) tile of \(B\) into shared memory, then computes a \(T\times T\)
output tile. Each loaded element is reused \(T\) times, so the global traffic
drops by a factor of about \(T\). The arithmetic intensity becomes
\(O(T)\) FLOP/byte.

```
for each tile k:
    load A_tile, B_tile into shared memory
    __syncthreads()
    each thread accumulates its outputs from shared memory
    __syncthreads()
```

The `__syncthreads()` calls are required because threads cooperate on the
loads; without them, one thread could read a tile before another has written
it.

## Latency hiding

A memory load has a long latency. The SM keeps many warps resident and switches
to another warp when the current one stalls. The effective throughput depends
on:

- **Memory-level parallelism:** enough independent loads in flight.
- **Occupancy:** enough warps to switch to.
- **Instruction-level parallelism:** independent arithmetic that can issue
  while a load is pending.
- **Register pressure:** more registers per thread reduce occupancy.

A kernel can be limited by any of these. Profiling tools report occupancy,
memory throughput, and stall reasons; optimising without measurement usually
optimises the wrong thing.

## See also

- [Roofline model](roofline-model.md)
- [Transformer](../foundations/transformer.md)
- [Wikipedia: CUDA](https://en.wikipedia.org/wiki/CUDA)
- [Wikipedia: Graphics processing unit](https://en.wikipedia.org/wiki/Graphics_processing_unit)

## References

1. NVIDIA (2024). *CUDA C++ Programming Guide.*
2. Kirk, D. B., & Hwu, W. W. (2016). *Programming Massively Parallel
   Processors: A Hands-on Approach.* Morgan Kaufmann.
3. Williams, S., Waterman, A., & Patterson, D. (2009). *Roofline: An Insightful
   Visual Performance Model for Multicore Architectures.* Communications of the
   ACM.
