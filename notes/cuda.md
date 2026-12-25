# CUDA - notes

## Host and Device

- Host: CPU-side code responsible for orchestration.
- Device: GPU-side code responsible for parallel computation.
- Kernel: function executed across GPU threads.
- CUDA programs are typically stored in `.cu` files and
  compiled using `nvcc`.

## Basic structure of CUDA program

1. allocate host memory (cpu)
2. allocate device memory (gpu)
3. transfer inputs (cpu -> gpu)
4. configure execution geometry
5. launch kernel
6. synchronize
7. transfer outputs
8. verify correctness
9. release resources

Resource Acquisition Is Initialization (RAII)
-> we could have written float* A = new float[N] instead of using std::vector in vector_add.cu, but then we would also need delete[] A. std::vector manages its own memory and automatically releases it when it goes out of scope.

## Memory Managmenet
cudaMalloc(&d_A, bytes)
1. allocate 'bytes' of device memory
2. store the resulting address inside 'd_A' -> need to pass address to modify 'd_A'

cudaMemcpy(destination, source, size, direction)

## Execution Hierachy
| Concept | Description |
|---|---|
| Thread | Individual logical execution instance|
| Warp | Group of 32 threads scheduled together on NVIDIA GPUs |
| Block | Group of threads that can work together through shared mem and synchronization |
| Grid | Collection of blocks launched for one kernel |
| SM | Hardware unit that executes thread blocks|

block assigned to SM for execution. SM can accomodate multiple blocks (subj. to resource constraints)

GPU schedules additional blocks as resources become available

^ explains how we can launch millions of htreads despite having far fewer physical execution units

NVIDIA GPUS use execution model called **Single Instruction, Multiple Threads (SIMT)**

Threads execute same instructon on different data

Warp
┌────────────────────────────────────────┐
│ Thread 0    C[0]  = A[0]  + B[0]       │
│ Thread 1    C[1]  = A[1]  + B[1]       │
│ Thread 2    C[2]  = A[2]  + B[2]       │
│ ...                                    │
│ Thread 31   C[31] = A[31] + B[31]      │
└────────────────────────────────────────┘

...which is efficient when threads perform similar work

but what if threads within the same warp need to follow different execution paths? This introduces **warp divergence**, which can reduce utilization becomes diffferent paths may need to execute separately with subsets of threads active

### Global thread indexing
i = bT = t, where
* b is block index (`blockIdx.x`)
* T is the # of threads per block (`blockDim.x`)
* t is the local thread index (`threadIdx.x`)

### Kernel launch:
`const int threads = 256;`
`const int blocks = (N + threads - 1) / threads;`

general syntax is `kernel<<<grid_size, block_size>>>(arguments);`

we are specifying how many blocks to launch, how many threads each block contains, and what arguments each thread receives

## Parallel Programming Concepts

- Data parallelism: perform the same operation on
  independent data elements.
- SIMT: Single Instruction, Multiple Threads.
- Warp divergence: threads within a warp follow different
  execution paths, potentially reducing utilization.
- Race condition: results depend on the execution order
  of conflicting, unsynchronized memory accesses.
- Memory coalescing: neighboring threads access adjacent
  memory locations, improving transaction efficiency.

## Synchronization

- Kernel launches are generally asynchronous with respect
  to the host.
- `cudaDeviceSynchronize()` waits for outstanding device work.
- `__syncthreads()` coordinates threads within a block.
- Excessive synchronization can reduce execution overlap.

## Performance Analysis

Arithmetic intensity:

$$
I = \frac{\text{FLOPs}}{\text{Bytes transferred}}
$$

Effective memory bandwidth:

$$
B_{\text{eff}} =
\frac{\text{Bytes read}+\text{Bytes written}}{T}
$$

Roofline model:

$$
P \leq \min(P_{\text{peak}}, B_{\text{peak}}I)
$$

- Compute-bound: limited by arithmetic throughput.
- Memory-bound: limited by memory bandwidth.
- Launch-bound: dominated by kernel dispatch overhead.

## Vector Addition

- Total work: O(N)
- Device storage: O(N)
- One thread per output element
- No inter-thread synchronization required
- Contiguous accesses enable memory coalescing
- Float32 arithmetic intensity: 1/12 FLOPs per byte
- Expected to be memory-bandwidth-bound for large inputs