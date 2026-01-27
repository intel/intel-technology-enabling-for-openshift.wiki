## Abstract 

The blog post *"Understanding NCCL Tuning to Accelerate GPU-to-GPU
Communication"* <sup>\[1\]</sup> provides a comprehensive introduction
to the tuning of the NVIDIA Collective Communications Library (NCCL).

A core design philosophy of NCCL is the allocation of just enough
Cooperative Thread Arrays (CTAs) to saturate the bandwidth of available
transports for large message sizes.In NCCL, if no enough CTAs are assigned to saturate the transport link,
it is called **bubble bottleneck**.  


However, without a precise understanding of how NCCL manages the
assignment of CTAs to specific transport and networking resources, it is
difficult to grasp how tuning functions in practice—especially when
applied to diverse hardware platforms and network topologies. A deep
understanding of NCCL tuning is essential for designing and implementing
similar features within the Habana Collective Communication Library
(HCCL).

CTAs represent the primary computing resources allocated for collective
operations. To properly tune NCCL for specific workloads, these
computing resources must be balanced against the underlying transport
and network infrastructure. In this document, we utilize Meta’s Grand
Teton platform as a reference architecture.

<div align="center">
  <img src="https://raw.githubusercontent.com/uMartinXu/intel-technology-enabling-for-openshift/main/docs/images/grand_teton_platform.png" 
       width="500" 
       alt="Grand Teton Platform Diagram" />
  <p><b>Grand Teton Platform</b></p>
</div>

Our analysis focuses primarily on scale-out networking via RoCE (RDMA
over Converged Ethernet). Since RoCE and InfiniBand both utilize the
RDMA IB Verbs interface and RDMA Network Interface Controllers (NICs),
the principles discussed here apply to both network types; specific
differences will be highlighted where necessary.

<div align="center">
  <img src="https://github.com/uMartinXu/intel-technology-enabling-for-openshift/blob/main/docs/images/grand_teton_network.png" 
       width="600" 
       alt="Grand Teton Platform Diagram" />
  <p><b>Grand Teton RoCE Network Topology</b></p>
</div>

For further details regarding the Grand Teton platform, please refer to
<sup>\[2\]</sup>. While we use NVIDIA GPUs as the primary example, the
concepts and methodologies established here can be readily extended to
other AI accelerators like Intel Gaudi.

To understand how NCCL tuning impacts performance, we must first examine
the underlying GPU computing architecture, specifically how resources
are managed at the hardware and software levels.

## **GPU Architecture: SIMT**

<div align="center">
  <img src="https://github.com/uMartinXu/intel-technology-enabling-for-openshift/blob/main/docs/images/GPU_SIMT.png" 
       width="500" 
       alt="GPU Architecture: SIMT" />
  <p><b>GPU Architecture: SIMT</b></p>
</div>

The GPU utilizes a parallel processing architecture designed for massive
throughput. While often categorized as **SIMD (Single Instruction,
Multiple Data)**, NVIDIA specifically employs a **SIMT (Single
Instruction, Multiple Threads)** model. This allows multiple threads to
execute the same instruction simultaneously across different data
points, making it ideal for high-throughput workloads like AI training
and scientific simulations.

A Streaming Multiprocessor (SM) is the fundamental, programmable
computing block inside a GPU that executes threads in parallel by
managing its Control Unit, Processing Unit Registers, and shared memory
etc. for a massive throughput architecture.

**Control Unit:** Responsible for instruction fetch, decoding, and warp
scheduling. It dispatches the same instruction to multiple processing
units simultaneously.

- **Program Counter (PC):** Tracks the memory address of the next
  instruction.

- **Instruction Register (IR):** Holds the instruction currently being
  executed.

- **Warp Scheduler:** Manages the execution of groups of 32 threads
  (known as a **warp**).

**Processing Unit (CUDA Cores**, **Tensor Cores):**

- **CUDA Cores:** Handle standard arithmetic and logic operations (FP32,
  INT32, FP64).

- **Tensor Cores:** Specialized hardware (4th Gen in the H100) designed
  for high-speed matrix-matrix multiplication, the backbone of AI
  workloads.

**Memory Hierarchy:**

- **Register File:** High-speed, on-chip storage partitioned among
  active threads. (e.g., 64K 32-bit registers per SM in the H100).

- **Shared Memory / L1 Cache:** A low-latency, software-managed memory
  space (256 KB in the H100) shared by all threads within a single
  Cooperative Thread Array (CTA) or Block.

- **Global Memory (VRAM/HBM):** High-capacity off-chip memory (High
  Bandwidth Memory) that stores the primary datasets and program
  instructions.

**Instruction Execution Flow:**

- **Fetch:** The Control Unit uses the PC to retrieve an instruction
  from memory.

- **Decode & Dispatch:** The Control Unit decodes the instruction and
  broadcasts it to the assigned processing units.

- **Execute:** All processing units execute the instruction in parallel.
  Each thread identifies its target data using its unique Thread
  ID and Block ID.

- **Store:** Results are written back to Shared Memory or Global Memory
  (HBM).

**Example: The NVIDIA H100 Architecture**  
The H100 architecture features **144 SMs**. Each SM is partitioned into
four processing blocks, each containing its own control logic and a
specialized mix of cores: 128 FP32 CUDA cores, 4 Tensor Cores, and
dedicated INT32/FP64 units.

<div align="center">
  <img src="https://github.com/uMartinXu/intel-technology-enabling-for-openshift/blob/main/docs/images/SM_architecture.png" 
       width="500" 
       alt="SM Architecture" />
  <p><b>SM Architecture</b></p>
</div>

## **The CUDA Programming Model**

**CUDA** (Compute Unified Device Architecture) is designed to maximize
hardware utilization by exposing the GPU's parallel capabilities through
a hierarchical software model.

- **Kernel:** A function executed on the GPU, compiled into **PTX
  (Parallel Thread Execution)** assembly code.

- **Thread:** The smallest unit of execution, running an instance of a
  kernel on a CUDA core.

- **Block (CTA):** A group of threads (typically 512 or 1,024) that
  execute on a single SM and can share data through **Shared Memory**.

- **Grid:** A collection of blocks that make up a full kernel launch.

<div align="center">
  <img src="https://github.com/uMartinXu/intel-technology-enabling-for-openshift/blob/main/docs/images/Grid.png" 
       width="500" 
       alt="Grid" />
  <p><b>Grid</b></p>
</div>



### **Execution Mapping on the SM**

To achieve peak performance, CUDA maps these software abstractions to
the hardware as follows:

- **Block Assignment:** Each Block (CTA) is statically assigned to a
  single SM. While a block cannot span multiple SMs, a single SM can
  host multiple blocks simultaneously if resources (registers, shared
  memory) permit.

- **Warp Execution:** Threads within a block are divided
  into **Warps** (32 threads). The SM schedules and executes these warps
  in SIMD fashion.

**Optimization Challenges**

- **Control Divergence:** Unlike CPUs, where each core has independent
  control logic, a GPU warp executes the same instruction across all 32
  threads. If a conditional statement (if/else) causes threads in a warp
  to follow different paths, the SM must serialize the execution of
  those paths. This is known as **control divergence** and can
  significantly degrade performance.

- **Warp Scheduling and Latency Hiding:** The GPU hides memory latency
  by over-subscribing the SM. If one warp is stalled (e.g., waiting for
  a data transfer from HBM), the hardware scheduler performs a
  near-instantaneous context switch to another ready warp. Because
  registers are pre-allocated, this switch is significantly faster than
  a CPU context switch.

- **Occupancy:** This is the ratio of active warps to the maximum
  supported warps per SM. Higher occupancy generally allows for better
  latency hiding.

**H100 Resource Example:**

The H100 supports up to **2,048 threads per SM** (64 warps or 32
blocks). With **65,536 registers** available per SM:

- If a kernel is configured for 2,048 threads, each thread is limited
  to **32 registers**.

- If a block size of **256 threads** is used, the SM can host **8
  blocks** simultaneously (8 blocks \* 256 threads = 2,048 threads),
  reaching 100% theoretical occupancy.

## Analysis of a Vector Addition Kernel 

<img src="https://github.com/uMartinXu/intel-technology-enabling-for-openshift/blob/main/docs/images/addVec_kernel.png"
style="width:6.5in;height:4.15208in"
alt="A screenshot of a computer program AI-generated content may be incorrect." />

The simple vecAdd kernel <sup>\[3\]</sup> serves as a fundamental model
for understanding the **Reduce** operation within collective
communication. In this context, the operation 

``` math
C\lbrack i\rbrack = A\lbrack i\rbrack + B\lbrack i\rbrack
```

 represents the core computational step:

- **Buffer A:** Represents the local data owned by the GPU, stored in
  the compute buffer.

- **Buffer B:** Represents remote data received from another node via a
  NCCL **receiving channel**.

- **Buffer C:** Represents the reduced result, which is then staged in a
  NCCL **sending channel** for further transmission.

At its core, a collective operation consists of three coordinated
actions: **Receiving**, **Computing**, and **Sending**. The design
philosophy of a collective library (like NCCL or HCCL) is to orchestrate
these three actions as efficiently as possible to maximize throughput.

**Mapping CUDA Resources to Collective Operations**

The provided code demonstrates the "Computing" phase. Following the SIMT
mechanism, the kernel assigns hardware resources using the following
abstractions:

- **threadsPerBlock (blockDim.x)**: The number of threads within a
  single Cooperative Thread Array (CTA).

- **blocksPerGrid**: The total number of CTAs in the grid.

- **blockIdx.x / threadIdx.x**: The unique identifiers used to map a
  specific thread to its corresponding data segment.

To launch the kernel, the software specifies the grid and block
dimensions:

VecAdd\<\<\<blocksPerGrid, threadsPerBlock\>\>\>(d_A, d_B, d_C, N);

In the context of NCCL, **blocksPerGrid** is often mapped to the number
of **CTAs**, which in turn defines the number of **Channels**. We will
explore the specific relationship between CTAs and Channels in the
following sections.

**Resource Matching and Pipelining**

The number of blocks and threads per block determines the total
computing power assigned to a collective operation. For a fixed message
size, increasing the thread count reduces the workload per thread,
theoretically accelerating the computation. However, because actual
throughput is constrained by the **RDMA NIC** and the physical network
fabric, the compute resources must be carefully matched to the available
transport and networking bandwidth to avoid bottlenecks.

To optimize this further, NCCL implements a **pipelining mechanism**.
Instead of processing a large message in a single monolithic block, the
library divides the message into multiple chunks. This allows the system
to overlap operations: while the SMs are computing one chunk of data,
the RDMA NIC can simultaneously transmit a previously handled chunk.
This pipelined execution is critical for hiding communication latency
and saturating the available network bandwidth.

## **NCCL Collective Communication Channels<sup>\[4\]</sup>**

A collective communication operation is composed of three primary
actions: **Receiving**, **Sending**, and **Computing**. To achieve peak
performance and avoid the bubble bottleneck, NCCL must orchestrate these actions by balancing available
computing and transport resources.

NCCL organizes these operations through **Channels**. A channel is a
logical communication path that encapsulates a specific allocation of
GPU computing resources (CTAs) and network transport resources (NIC
Queue Pairs). By dividing the user’s input data across multiple
channels, NCCL enables massive parallelism at the channel level.

**Channel Architecture and Buffer Management**

<div align="center">
  <img src="https://github.com/uMartinXu/intel-technology-enabling-for-openshift/blob/main/docs/images/NCCL_sending_channel.png" 
       width="700" 
       alt="NCCL Sending Channel" />
  <p><b>NCCL Sending Channel</b></p>
</div>

<div align="center">
  <img src="https://github.com/uMartinXu/intel-technology-enabling-for-openshift/blob/main/docs/images/NCCL_Receiving_channel.png" 
       width="700" 
       alt="NCCL Receiving Channel" />
  <p><b>NCCL Receiving Channel</b></p>
</div>

As illustrated in the diagrams above, each channel utilizes dedicated
buffers for sending and receiving operations. A specific CUDA Block
(CTA) is assigned to manage the workload within each channel.

- **Data Partitioning:** Each channel is responsible for a contiguous
  segment of the input data. The size of this segment is determined by
  the total element count and the number of active channels.

- **Buffer Allocation:** NCCL allocates a fixed-size buffer for each
  channel. The capacity and behavior of this buffer depend on the chosen
  communication protocol: **Simple**, **LL (Low Latency)**,
  or **LL128**. Users can override the default buffer size via
  the NCCL_BUFFERSIZE environment variable. According to [6] 
`For collectives we have a 4MB buffer cut into 8x 512K chunks indeed. AllReduce/Ring, Allgather, and ReduceScatter will send 2 chunks at a time (hence 1MB), while Broadcast, Reduce and AllReduce/Tree will use the 8 chunks independently.`
`For point-to-point, and because those require much more memory to be able to talk to many peers at once in the context of an alltoall operation, we're reduced the FIFO size by a factor 4 (SENDRECV_SLICEFACTOR as you mention) to avoid using too much memory. Hence the 8x 128K chunks, as you could confirm with your experiment.`

- **Outer Loop Iterations:** If the data assigned to a channel exceeds
  its buffer capacity, NCCL employs an "outer loop" mechanism. The data
  is processed in segments equal to the buffer size, cycling through as
  many iterations as necessary to complete the operation.

**Pipelining and Step Execution**

Within each outer loop iteration, NCCL implements a **pipelining
mechanism** by dividing the channel buffer into a fixed number
of **steps** (typically 8, configurable via NCCL_STEPS).

This pipelined approach allows different segments of the data to exist
in different stages of the "Receive-Compute-Send" lifecycle
simultaneously. By overlapping computation (e.g., reduction) with data
transfers, NCCL ensures that the communication hardware remains
saturated, maximizing overall throughput.

**Synchronization and the CPU Proxy**

The channel buffer operates as a **circular (ring) buffer**, managed
by **Head** and **Tail** pointers. The "Producer" updates the Tail,
while the "Consumer" updates the Head. To synchronize these pointers
between the GPU (CUDA kernel) and the network hardware, NCCL utilizes
a **CPU Proxy thread**.

- **Role of the CPU Proxy:** The proxy thread acts as an orchestrator,
  interacting with the Network Interface Card (NIC) drivers (such as IB
  Verbs for InfiniBand/RoCE). It monitors the Head/Tail pointers to
  ensure that the GPU’s memory operations are perfectly synchronized
  with the NIC’s transmission state.

- **Flow Control (CTS Protocol):** To prevent network congestion and
  buffer overflow, NCCL implements a receiver-driven **Clear To Send
  (CTS)** protocol. The sender only transmits data when the receiver
  signals that buffer space is available. This signal is sent via a
  high-priority, dedicated Queue Pair (QP).

- **CPU Pinning:** To feed high-speed RDMA NICs without latency, the CPU
  Proxy threads are typically pinned to dedicated CPU cores. These cores
  often run in a "busy polling" loop to minimize response time. On a
  system with 8 GPUs, it is common to see 8 CPU cores at 100%
  utilization solely managing this synchronization traffic.

**Transport and Hardware Constraints**

Each channel is generally assigned a single **Queue Pair (QP)** for data
transmission. However, to fully saturate the bandwidth of modern NICs,
users can increase the number of QPs using
the NCCL_IB_QPS_PER_CONNECTION variable. This is particularly effective
in **Peer-to-Peer (P2P)** or **All-to-All** operations where no
reduction computation is required, allowing the NIC to utilize more
resources to match the GPU's copy throughput.

Furthermore, hardware topology—such as the **Meta Grand
Teton** platform—introduces physical constraints. In these
architectures, multiple GPUs and NVMe devices often share the
same **PCIe bus** when performing DMA transfers to the RDMA NIC. This
shared path can lead to contention, which must be accounted for during
the tuning process.

With this structural understanding of how NCCL maps software blocks to
hardware channels, we can now evaluate the specific parameters and
strategies used in **NCCL Tuning**.

## NCCL Tunning

NCCL native **cost model** in charge of the **default** tunning
**decision** on the **protocol** and **algorithm** by evaluating the
cost of collective operations through the time consumption basing on
GPU, topology, network, and algorithmic properties to provide best
out-of-the-box performance.

NCCL provides automatic configuration that works well for most scenarios
without user intervention., algorithms, and protocols based on hardware
topology and message characteristics.

Once operations are enqueued, the decision chunks size(**buffering)**
and **Cooperative Thread Array (CTA)** quantity (including
threadsPerBlock/blockDim.x - **the number of threads in a channel** and
blocksPerGrid – **the channel number**) are determined by the **dynamic
scheduling algorithm**.

- More CTAs are needed for driving peak bandwidth.

- Smaller chunks and fewer CTAs are better for smaller message size
  collectives for better pipelining and latency.

- With many operations running in [NCCL Group
  Call](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/api/group.html#ncclgroupend) [semantics](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/api/group.html#ncclgroupend),
  fewer CTAs are allowed for the parallel execution.

**Tuner plugins** are the recommended method to provide a mechanism to
override NCCL default tuning decisions, made by the cost model.

Increasing the CTAs, the NCCL performance is better, but we must
evaluate the performance using the end2end workload.

Below environment variables <sup>\[5\]</sup> can be used to tun NCCL
manually

**NCCL_MAX(MIN)\_NCHANNELS / NCCL_MAX(MIN)\_NRINGS -** the number
of **channels** NCCL can use. Reducing the number of channels also
reduces the number of CUDA blocks used for communication, hence the
impact on GPU computing resources. This environment variable has been
superseded by NCCL_MAX_CTAS 

**NCCL_MAX(MIN)\_CTAS -** Set the number of CTAs the NCCL should use. We
can simply map CTA with a GPU Streaming Multiprocessor (SM)

**NCCL_BUFFSIZE -** the size of the buffer used by NCCL when
communicating data between pairs of GPUs.

**NCCL_IB_QPS_PER_CONNECTION -** Sets the number of InfiniBand (IB)
queue pairs to use for each connection between two ranks to saturate the
RDMA NIC resources . **Default value is** 1

**NCCL_IB_SPLIT_DATA_ON_QPS** - **Value 0 (Round-Robin):** Requests are
assigned to QPs in a round-robin fashion. This is generally preferred
for small messages or to maintain order. **Value 1 (Split - Default in
newer versions):** Large messages are split evenly across all QPs. This
maximizes bandwidth usage but may introduce latency for smaller
operations.

## Tuning Example

You can reference [case
study](https://developer.nvidia.com/blog/understanding-nccl-tuning-to-accelerate-gpu-to-gpu-communication/#case_study_spot-fixing_default_tuning%C2%A0)

<div align="center">
  <img src="https://github.com/uMartinXu/intel-technology-enabling-for-openshift/blob/main/docs/images/NCCL_tuning_example.png" 
       width="500" 
       alt="NCCL Tuning Example" />
  <p><b>NCCL Tuning Example</b></p>
</div>

## Conclusion

The core design philosophy of NCCL—allocating the minimum necessary
compute resources (CTAs) to saturate available transport and network
bandwidth—has profoundly influenced the architectural direction
of **HCCL** tuning features. By balancing the "just enough compute"
principle with high-throughput networking, we can achieve optimal
efficiency without over-subscribing GPU resources.

A key takeaway from this analysis is the value of a robust,
automated **out-of-the-box configuration**. Implementing a native cost
model within HCCL that dynamically selects the best algorithms and
protocols based on the specific hardware topology will ensure peak
performance with minimal user intervention.

Furthermore, HCCL benefits from a unique hardware-software co-design.
The integration of a **built-in RDMA NIC engine** and a **3-ply
networking** architecture allows for a more concise and streamlined
implementation. This native integration reduces software overhead and
simplifies the data path, achieving high-performance communication
without the external complexities often associated with technologies
like GPUDirect.

### Reference

\[1\] [*Understanding NCCL Tuning to Accelerate GPU-to-GPU
Communication*](https://developer.nvidia.com/blog/understanding-nccl-tuning-to-accelerate-gpu-to-gpu-communication/)

\[2\] [RDMA over Ethernet for Distributed AI Training at Meta
Scale](https://cs.stanford.edu/~keithw/sigcomm2024/sigcomm24-final246-acmpaginated.pdf)

\[3\] [NVIDIA CUDA C++ Programming Guide - Introduction to CUDA
C++](https://www.google.com/url?sa=E&q=https%3A%2F%2Fdocs.nvidia.com%2Fcuda%2Fcuda-c-programming-guide%2Findex.html%23introduction-to-cuda-c)

\[4\] <https://github.com/NVIDIA/nccl>

\[5\] [NVIDIA Collective Communication Library (NCCL)
Documentation](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/index.html)

\[6\] [NVIDIA Collective Communication Library (NCCL) gitHub issue # 544](https://github.com/NVIDIA/nccl/issues/544)
