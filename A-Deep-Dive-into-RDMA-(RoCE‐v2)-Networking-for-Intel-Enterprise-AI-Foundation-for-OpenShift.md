
## **Abstract**

Featuring an integrated RoCE-v2 engine, the Intel Gaudi AI Platform
provides a unified RDMA networking fabric. This architecture supports
both **scale-up** networking (interconnecting accelerators within a
single node) and **scale-out** networking (connecting accelerators
across multiple nodes). This standardized approach to RDMA is consistent
with other industry-leading AI infrastructures, such as Meta’s Grand
Teton, which also rely on InfiniBand and RoCE for high-performance
interconnectivity.

<div align="center">
  <img src="https://raw.githubusercontent.com/uMartinXu/intel-technology-enabling-for-openshift/main/docs/images/Guadi_AI_Platform_with_Built_in_RoCE_v2_Network.png" 
       width="500" 
       alt="LLM Data Stream" />
  <p><b>Guadi AI Platform with Built in RoCE v2 Network</b></p>
</div>

To effectively develop and optimize the Gaudi AI network
stack—specifically the Collective Communication Library (CCL),
RDMA-core, and the Linux kernel’s InfiniBand subsystem—it is essential
to perform a deep dive into RDMA networking principles.

In this analysis, we reference industry standards such as the
open-source **NCCL** framework and the **Mellanox mlx5
driver** architecture to provide a comprehensive overview of the RDMA
network stack.

### RDMA Protocol

We begin by comparing the InfiniBand, RoCEv1, and RoCEv2 protocols, as
illustrated in the diagrams below.

<div align="center">
  <img src="https://raw.githubusercontent.com/uMartinXu/intel-technology-enabling-for-openshift/main/docs/images/InfiniBand_and_RoCE_Protocol.png" 
       width="500" 
       alt="InfiniBand and RoCE Protocol" />
  <p><b>InfiniBand and RoCE Protocol</b></p>
</div>



**InfiniBand (IB)** is a high-speed, low-latency interconnect standard
specifically engineered to network GPUs across nodes for AI scale-out.
Unlike general-purpose Ethernet, it utilizes Remote Direct Memory Access
(RDMA) to move data directly between system memories without CPU
involvement, achieving sub-microsecond latencies. With hardware-level,
credit-based flow control ensuring a lossless fabric, InfiniBand remains
the industry standard for massive parallel workloads, such as LLM
training.

**RoCEv2 (RDMA over Converged Ethernet version 2)** encapsulates
InfiniBand transport packets into standard UDP/IP headers, allowing RDMA
traffic to be routed across Layer 3 networks. It is a compelling
alternative to InfiniBand, delivering near-equivalent performance on
commodity Ethernet hardware, which reduces equipment costs and avoids
vendor lock-in. By leveraging existing Ethernet infrastructure and
IP-based management tools, users gain the low-latency and CPU-offload
benefits of RDMA with greater scalability and flexibility than
proprietary fabrics.

**The table below compares key transport layer details:**

<div align="center">
  <img src="https://raw.githubusercontent.com/uMartinXu/intel-technology-enabling-for-openshift/main/docs/images/InfiniBand_and RoCE_Transport_Layer_Comparation.png" 
       width="500" 
       alt="InfiniBand and RoCE Transport Layer Comparation" />
  <p><b>InfiniBand and RoCE Transport Layer Comparation</b></p>
</div>

InfiniBand and RoCE Transport Layer Comparation

Although Gaudi’s integrated RoCE engine supports MAC-based,
zero-configuration RoCEv1, its single-subnet limitation makes it less
ideal for large-scale deployments. Therefore, we focus exclusively
on **RoCEv2**. To support IP-based RoCEv2 across massive, cross-subnet
AI clusters, network operators are typically used to automate IP and
routing configurations within Kubernetes/OpenShift environments.

Traditionally, RDMA networks were primarily deployed for storage
applications due to their low CPU overhead and latency. However, thanks
to pioneering work by companies like **Meta** in deploying RoCE Network
for large-scale AI training, the industry has gained significant
operational experience in scaling these fabrics for modern AI workloads.

### RoCE Network Congestion Control

Unlike InfiniBand, RoCE is not inherently a lossless fabric, making
congestion control a significant challenge in AI networking. While using
a **3-ply topology** to segment AI data streams into independent
networks can mitigate congestion, effective congestion control remains a
primary hurdle in designing and implementing the software stack for
RoCEv2. Several industry solutions have emerged to address this.

Meta has reported that the mainstream congestion control
technology, **DCQCN** (Data Center Quantized Congestion Notification),
is difficult to tune at scale and was subsequently abandoned in their
deployments. Instead, Meta designed a **receiver-driven traffic
admission** strategy via the collective communication library. This
approach limits the amount of "in-flight" data in the network,
significantly reducing congestion during AI training. In this model, the
receiver side issues a **Clear To Send (CTS)** message to the sender to
trigger the data stream. This mechanism is now a core component
of **NCCL**.

In a typical NCCL implementation, the GPU handles the heavy lifting of
computation and internal memory movement via CUDA kernels. However,
because most GPUs cannot issue network commands directly to the NIC,
NCCL spawns a **CPU helper thread** (CPU proxy) to interact with the
drivers (such as IB Verbs).

The CPU proxy acts as an orchestrator, synchronizing GPU memory
operations with the NIC’s transmission capabilities and enforcing the
receiver-driven (CTS) protocol. To feed high-speed 400G networks without
latency, these CPU cores are typically pinned and run in
a **busy-polling loop**. This results in high resource consumption: in
an 8-GPU system, it is common to see 8 dedicated CPU cores running at
100% utilization solely to manage network traffic.

<div align="center">
  <img src="https://raw.githubusercontent.com/uMartinXu/intel-technology-enabling-for-openshift/main/docs/images/CPU_proxy_for_the_receiver_driven traffic.png" 
       width="700" 
       alt="CPU proxy for the receiver driven traffic" />
  <p><b>CPU proxy for the receiver driven traffic</b></p>
</div>



Intel Gaudi also utilizes a CTS-based, receiver-driven mechanism.
However, thanks to its integrated network engine tailored specifically
for collective communications, this support is offloaded to the Gaudi
Firmware and Hardware.

By moving the CTS handshake and orchestration from the software layer to
the hardware, Gaudi eliminates the need for a CPU proxy. This offload
significantly simplifies the CCL implementation and improves overall
system performance by liberating CPU resources for other tasks. This
architectural advantage not only enhances throughput but also reduces
the **Total Cost of Ownership (TCO)**.

### RoCE-v2 packet

<div align="center">
  <img src="https://raw.githubusercontent.com/uMartinXu/intel-technology-enabling-for-openshift/main/docs/images/RoCE_v2_Packet.png" 
       width="500" 
       alt="RoCE-v2 Packet" />
  <p><b>RoCE-v2 Packet</b></p>
</div>

RoCE-v2 reuses the standard TCP/IP protocol, UDP, IP ethernet layer
protocol, we will not elaborate them here. Let’s mainly focus on the
InfiniBand transport layer and RDMA Payload.

**InfiniBand Base Transport Header (BTH)**

- Opcode (8b): Specifies the RDMA operation (e.g., SEND, RDMA
  WRITE, RDMA READ, ATOMIC).

- Pad/Flags (8b): Controls padding and packet flags (e.g.,
  acknowledgment requests).

- Packet Sequence Number (PSN, 24b): Ensures reliable delivery (detects
  drops/retransmits).

- Destination QP (24b): Identifies the remote Queue Pair (application
  endpoint).

- AckReq (1b): Requests an immediate acknowledgment (used in Reliable
  Connected mode).

**RDMA Payload** Contains the actual data or metadata for:

- RDMA WRITE: Data pushed to remote memory (zero-copy).

- RDMA READ: Data pulled from remote memory.

<!-- -->

- SEND: Traditional message-passing (CPU involvement).

- ATOMIC: Remote atomic operations (e.g., fetch-and-add).

The InfiniBand (IB) Transport Layer sits above the network layer
(L3) and ensures the features

- **Reliable Delivery** - Uses acknowledgments (ACKs) and automatic
  retransmission for data integrity.

- **Queue-Based Communication** - Uses Queue Pairs (QPs) for
  send/receive operations.

- **Zero-Copy RDMA** - Enables direct memory access between nodes
  without CPU involvement.

- **Flow Control** - Prevents congestion via credit-based link-level
  flow control. (Not for RoCE)

- **Multipathing** - Supports LID (Local ID) routing for redundancy and
  load balancing.

We will introduce the detail of the Key Components implemented in Gaudi
Network.

**Queue Pairs (QPs)** Each application creates Queue Pairs
(QPs) consisting of Send Queue (SQ) for Outgoing requests and Receive
Queue (RQ) for Incoming requests. We only use the Reliable Connected
(RC) which Guarantees in-order delivery.

**Work Requests (WRs)** Applications post Work Requests (WRs) to QPs to
initiate transfers and Send data to a remote node. And RECV to prepare a
buffer for incoming data. RDMA READ to Pull data from remote memory.
RDMA WRITE to Push data to remote memory (zero-copy).

**Completion Queue (CQ)** Notifies the CPU when an operation completes
(via polling or interrupts).

## RDMA QP Reliable Connection (RC)

**Reliable Connection** is the primary transport service used by
Collective Communication Libraries (CCL). Understanding the RC mechanism
is fundamental to designing and tuning high-performance CCL frameworks,
especially in AI and HPC environments.

The RC Queue Pair (QP) is the most sophisticated transport service in
RDMA. Unlike **Unreliable Datagram (UD)**, the RC engine guarantees
in-order delivery and data integrity, offloading retransmissions
entirely to the RDMA NIC hardware without CPU intervention.

**The QP Context: The State Machine**

The **QP Context** acts as the hardware-resident state machine for the
transport. For every active RC connection, the NIC maintains:

- **Next Send PSN (nPSN):** The sequence number to be assigned to the
  next outgoing packet.

- **Expected Receive PSN (ePSN):** The sequence number the receiver
  expects from the remote sender.

- **ACK Timeout / Retry Count:** Parameters defining the hardware
  wait-time before retransmission and the maximum number of retry
  attempts.

- **Path MTU:** The Maximum Transmission Unit for the RDMA transport
  layer.

- **R_Key / L_Key:** Memory protection keys used to validate remote and
  local memory access.

**The Six Phases of RC Transport**

<div align="center">
  <img src="https://raw.githubusercontent.com/uMartinXu/intel-technology-enabling-for-openshift/main/docs/images/RoCE_NIC_QP_Reliable_Connection.png" 
       width="700" 
       alt="RoCE NIC QP Reliable Connection" />
  <p><b>RoCE NIC QP Reliable Connection</b></p>
</div>

As illustrated in above architecture diagram, the RC transport process
consists of six distinct phases:

**1. The Pipelined DMA Mechanism**

Modern RDMA NICs (such as NVIDIA ConnectX or Intel Gaudi) utilize
a **Sliding Window** for DMA fetching. Instead of a simple "one-by-one"
pull, the NIC maintains a pipeline of "in-flight" data between Host RAM
and its internal buffers.

- **DMA Issuance:** When the NIC processes an RDMA_Write request, it
  issues multiple concurrent PCIe Read Requests. To maximize PCIe bus
  utilization, it fetches large blocks (e.g., 32KB or 64KB) split into
  multiple 256/512-byte PCIe Transaction Layer Packets (TLPs).

- **Internal Buffering:** Data returns from Host RAM into the
  NIC’s **Internal TX Buffer (FIFO)**. This buffer is sized to hold
  several MTUs' worth of data to ensure the network wire remains
  saturated even during transient PCIe latencies.

**2. Message Segmentation**

The RDMA message (e.g., a 512KB payload) is segmented into packets based
on the **QP Path MTU**. A Packet Sequence Number (PSN) is assigned to
each packet sequentially to ensure strict order tracking.

**3. Packaging and MTU Management**

The RDMA engine encapsulates the payload by adding the BTH (Base
Transport Header), UDP, IP, and Ethernet headers. Three distinct MTUs
must be synchronized:

- QP Path MTU: The RDMA transport layer payload size.

- Ethernet Port MTU: The local node's physical port configuration.

- Switch Port MTU: The maximum frame size allowed by the network fabric.

**Note on Performance:** A larger QP Path MTU reduces protocol overhead
but can increase tail latency. While standard RDMA typically uses a 4K
MTU, Gaudi architectures often utilize an 8K (8192-byte) Path MTU to
optimize throughput for LLM training and inference.

Total Packet Size Calculation (Example: Gaudi 8K MTU):

- L2/L3 Headers (Ethernet+IP+UDP): ~42 bytes

- BTH (Base Transport Header): 12 bytes

- RETH (RDMA Extended Header): 16 bytes (Only in the first packet of a
  write)

- RDMA Payload: 8192 bytes

- ICRC + FCS (Checksums): 8 bytes

- Total Size: ≈ 8270 bytes (Requires a Jumbo Frame setting of 9000+
  bytes on the switch).

**4. Transport to Destination**

The packet is transmitted across the fabric. The infrastructure must
support the calculated frame size to avoid fragmentation.

**5. ACKing and Hardware Retransmission**

The RC engine handles reliability via a hardware-level handshake:

- **ACK (Acknowledgment):** If the destination NIC receives a packet
  where the PSN matches the ePSN, it returns an ACK. The source then
  advances its nPSN and releases the data from its internal buffer.

- **Timer and Retry:** Upon sending, the source NIC starts a timer. If
  no ACK arrives within the **ACK Timeout** period, the hardware
  automatically retransmits the packet, up to the **Retry Count**.

- **NACK (Negative ACK):** If the destination receives a PSN higher than
  the ePSN, it indicates a dropped packet. The receiver sends
  a **Sequence Error NACK**, triggering immediate hardware-level
  recovery at the sender.

- **Duplicate Packets:** If the received PSN is lower than the ePSN, it
  is treated as a duplicate; the packet is dropped, but a fresh ACK is
  sent to synchronize the sender.

**6. Progression**

Upon a successful handshake, the **ePSN** (receiver)
and **nPSN** (sender) increment, and the sliding window advances to
process the next segment of the RDMA message.

## Zero-Copy RDMA

Zero-Copy RDMA is the mechanism that enables the high-performance
throughput of Reliable Connections. It eliminates the overhead found in
traditional TCP/IP networking, where data handling requires multiple
memory copies and expensive context switches (traps) between user and
kernel space.

Even compared to **DPDK**, which moves I/O drivers to user space,
Zero-Copy RDMA goes further by offloading the entire transport logic to
the hardware. Data moves directly from CPU or GPU memory to the RNIC,
resulting in maximum throughput and near-zero CPU utilization.

(Place holder: Diagram To Be Added)

**1. RDMA Memory Registration (MR)**

For the NIC to access user-space memory directly, the application must
perform **Memory Registration**:

- **API Invocation:** The application (e.g., NCCL's CPU_proxy)
  calls ibv_reg_mr(), passing the virtual address and buffer length to
  the kernel’s RDMA subsystem.

- **Page Pinning:** The kernel "pins" these physical RAM pages, ensuring
  they are not swapped to disk or relocated by the OS. This provides the
  NIC with a stable physical target.

- **Physical Address Mapping:** The driver uses ib_umem_get() to walk
  the Virtual Memory Area (VMA) and generate a **Scatter-Gather List
  (SGL)** of the physical pages.

- **The MTT:** The driver programs this SGL into the **Memory
  Translation Table (MTT)** on the NIC. This allows the NIC to translate
  the application's virtual addresses into physical DMA addresses.

- **Keys (lkey/rkey):** The process returns an **lkey** (for local
  access) and an **rkey** (for remote access). These act as secure
  handles for the registered memory.

**2. The Data Transfer Workflow**

Once registered, data moves through a streamlined path:

(Place holder: Sample Code To Be Added)

1.  **WR Preparation:** The application creates a **Work Request
    (WR)** containing the virtual address and the **lkey**.

2.  **Posting to Queue:** The application "posts" the WR to the **Send
    Queue (SQ)** via a direct write to the NIC’s memory mapped I/O (PCIe
    BAR space), bypassing the kernel.

3.  **Hardware Translation:** The NIC uses the **lkey** to look up
    the **MTT** entry, translating the virtual address into physical RAM
    addresses.

4.  **Direct DMA:** The NIC’s DMA engine reads the data directly from
    the pinned RAM. The data flows over the PCIe bus to the NIC for
    packetization and transmission.

By offloading both address translation and data movement to the
hardware, RDMA achieves the **Zero-Copy** ideal: data moves from the
application buffer to the wire without a single CPU-based copy.

### QP Connection Initialization

*(Placeholder: To be expanded—typically covers the transition from Reset
-\> Init -\> RTR (Ready to Receive) -\> RTS (Ready to Send) states via
IB Verb calls.)*

### QP Migration

*(Placeholder: To be expanded—covers the process of moving a QP from one
physical port to another or handling failover in high-availability
configurations.)*

## Reference
