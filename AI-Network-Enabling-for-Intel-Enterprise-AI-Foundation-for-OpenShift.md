## Abstract

The [Intel® Enterprise AI Foundation for OpenShift*](https://github.com/uMartinXu/intel-technology-enabling-for-openshift#overview)<sup>\[1\]</sup> integrates and
optimizes a production-ready AI software stack for Intel’s distributed
AI compute and networking solutions. This paper explores the
implementation of RDMA over Converged Ethernet (RoCE) within the Intel®
Gaudi® AI architecture, specifically addressing scale-up and scale-out
networking requirements for Transformer-based Large Language Models
(LLMs).

With the deep understanding of the **Transformer** Architecture and **Parallel
Computing** for **Collective Communication** in AI Networks, as well as the
unique "3-ply" networking topology facilitated by Gaudi’s integrated
RoCE engines, this paper provides an in-depth examination of the **Habana
Collective Communications Library (HCCL)** centric full-stack software to
enable the AI network, detailing the software-hardware co-design
necessary to maximize throughput and mitigate latency. By comparing
Gaudí’s architecture with industry standards such as **NVIDIA’s NCCL** and
Meta’s Grand Teton, this paper highlights the performance benefits and
trade-offs inherent in Gaudí’s innovative built-in networking design.
Ultimately, this paper serves as a comprehensive reference for partners
and developers to evaluate, deploy, and optimize high-performance AI
networking on the Intel Enterprise AI platform.

**  **

## **Understanding Transformer Architecture and Parallel Computing for Collective Communication in AI Networks**

Unlike traditional TCP/IP networks designed for the World Wide Web or
standard data center intranets, AI networks are specifically engineered
to support the high-speed, low-latency requirements of Large Language
Model (LLM) training and inference. The data flow patterns in AI
workloads differ significantly from conventional internet traffic.

A deep understanding of the **LLM Data Stream** and **Transformer
architecture** is the first step in working with AI networking. We can
analyze the LLM data stream through three primary dimensions:

<div align="center">
  <img src="https://raw.githubusercontent.com/uMartinXu/intel-technology-enabling-for-openshift/main/docs/images/LLM_data_stream.png" 
       width="600" 
       alt="LLM Data Stream" />
  <p><b>LLM Data Stream</b></p>
</div>

- **(h) Hidden Dimension / Model Dimension (**$`d_{model}`$**):** The
  size of the vector representation for each token. In the original
  "Attention Is All You Need" <sup>\[2\]</sup> paper, $`d_{model}`$ is 512; in
  GPT-3 175B, $`d_{model}`$ is 12,288 (12K). $`d_{embed}`$ is typically
  the same value as $`d_{model}`$ during the embedding stage.

- **(s) Sequence Dimension:** The length of each sequence (e.g., 512 or
  2,048 tokens per sentence).

- **(b) Batch Dimension:** The number of sequences processed in parallel
  (e.g., 32 sequences)

While "Attention Is All You Need" <sup>\[2\]</sup> introduced the
original encoder-decoder Transformer architecture, modern LLMs almost
exclusively use a **decoder-only** architecture. We can use the GPT-3
175B model parameter breakdown\[\] to understand this architecture. For
Transformer-based LLMs, thousands of GPUs must coordinate to complete
training.

<div align="center">
  <img src="https://raw.githubusercontent.com/uMartinXu/intel-technology-enabling-for-openshift/main/docs/images/GPT_3_175B_Transformer_LLM_Parameters_Breakdown.png" 
       width="900" 
       alt="GPT_3_175B_Transformer_LLM_Parameters_Breakdown" />
  <p><b>decoder-only Transformer and GPT-3 175B Transformer LLM Parameters Breakdown</b></p>
</div>

To coordinate GPUs for LLM training, the Hugging Face community
summarized three main challenges in *The Ultra-Scale Playbook: Training
LLMs on GPU Clusters* <sup>\[3\]</sup>:

1.  **Memory Usage:** Ensuring that the training or inference steps fit
    within the available GPU memory.

2.  **Compute Efficiency:** Reducing time spent on data transfer and
    synchronization between GPUs.

3.  **Communication Overhead:** Minimizing overhead by properly
    designing, implementing, and optimizing Collective Communication
    algorithms and AI network topologies to work seamlessly with
    Parallel Computing algorithms. This is a primary focus of this
    paper.

**Parallel Computing Algorithms** and **Collective Communication
Primitives** are the core of AI networking solutions to these
challenges. AI network capabilities are exposed to upper-layer
frameworks—such as PyTorch and TensorFlow—via specialized **Collective
Communication Libraries (CCLs)**. These libraries facilitate the
parallel computing requirements necessary to coordinate and synchronize
thousands of GPUs or AI accelerators working in tandem.

Currently, foundational knowledge regarding LLM Transformer
architectures, parallel computing, and CCLs is scattered across
disparate research papers, technical blogs, and hardware
specifications—many of which are highly academic. To help engineers
grasp this knowledge for **Enterprise AI Networking**, we have developed
the paper "[Understanding Transformer Architecture and Parallel Computing for Collective Communication in AI Network](https://github.com/intel/intel-technology-enabling-for-openshift/wiki/Understanding-Transformer-Architecture-and-Parallel-Computing-for-Collective-Communication-in-AI-Networks)" <sup>\[4\]</sup>. This paper
establishes a foundation by clarifying LLM data stream concepts that are
often inconsistently defined in the industry. Using GPT-3 as a primary
example, we introduce the decoder-only architecture, followed by an
analysis of modern **Mixture-of-Experts (MoE)** models
like **DeepSeek**. We then provide a deep dive into the parallel
computing algorithms that form the core of AI networking. For those
working on **Intel Enterprise AI**, a consolidated understanding of
these fields is essential; this paper serves as your entry point.

## 5D Parallelism and Collective Communication

The diagram below from <sup>\[3\]</sup> effectively illustrates the five
parallelism algorithms utilized in modern LLM workloads and their
corresponding Collective Communication primitives. This helps us deeply
understand how Collective Communication and Parallel Computing work
together on Transformer-based LLMs. To fully understand the detail
please reference <sup>\[3\]</sup>

- **Point-to-Point (P2P):** Represented by the red diamonds at the
  pipeline boundaries, this primitive is utilized by **Pipeline
  Parallelism (PP)** to transfer token hidden states between stages. To
  minimize pipeline bubbles, the LLM data stream is split along the
  batch dimension into micro-batches.

- **AllGather (AG) \[Weights\]:** Depicted by the purple circles, this
  primitive is used by **ZeRO-3/FSDP** (Fully Sharded Data Parallel). As
  noted in the diagram, this is the only communication primitive
  responsible for moving model **parameters** (weights) rather than
  activations. It synchronizes and gathers the sharded weights on each
  GPU to perform the forward or backward pass.

- **AllGather (AG) \[Activations\]:** Shown as teal diamonds, this
  primitive is utilized by **Context Parallelism (CP)**. It gathers the
  Key-Value (KV) cache (or queries/keys, depending on implementation)
  calculated on distinct GPUs for different segments of the token
  sequence. With the gathered data, GPUs can compute attention across
  the global context.

- **ReduceScatter (RS) & AllGather (AG) \[TP/SP\]:** Represented by
  the blue diamonds, these primitives define the **Tensor Parallelism
  (TP)** and **Sequence Parallelism (SP)** domains. **ReduceScatter** is
  executed at the end of a TP block, summing partial results and
  scattering data along the sequence dimension for the SP domain (e.g.,
  LayerNorm). Conversely, at the end of the SP
  domain, **AllGather** collects the full sequence of hidden states to
  serve as input for the next TP layer.

- **AllReduce (AR):** While AR is not explicitly labeled in the 5D
  Parallelism diagram, it remains the primary primitive for
  synchronizing data among GPUs. In architectures leveraging Sequence
  Parallelism, the standard AR operation is effectively decomposed into
  the ReduceScatter and AllGather operations shown in the blue blocks.
  Despite this decomposition, AR remains a primary benchmark used to
  evaluate the raw performance of Collective Communication Libraries.

- **All2All:** Represented by the green diamonds in the **Expert
  Parallelism (EP)** domain, this primitive is essential for
  Mixture-of-Experts (MoE) models. It routes specific token hidden
  states from a source GPU to the appropriate "Expert" module on a
  destination GPU. After the Feed-Forward Network (FFN) operation,
  All2All is invoked a second time to route the results back to the
  original source GPU.

<div align="center">
  <img src="https://raw.githubusercontent.com/uMartinXu/intel-technology-enabling-for-openshift/main/docs/images/5D_Parallelism_and_Collective_Communication.png" 
       width="800" 
       alt="5D Parallelism and Collective Communication" />
  <p><b>5D Parallelism and Collective Communication</b></p>
</div>

**Inference Considerations and Parallelism**
Parallel computing and collective communication protocols play a pivotal
role in LLM inference. Tensor Parallelism (TP), utilizing ReduceScatter
(RS) and AllGather (AG) primitives, has become a standard in widespread
model deployments. Furthermore, as Mixture-of-Experts (MoE) emerges as
the dominant Transformer architecture, Expert Parallelism (EP)—relying
on All2All primitives—has become essential.

While inference technically mirrors the forward pass of training, it
entails distinct operational requirements. Latency is paramount,
with Time To First Token (TTFT), Tokens Per Second (TPS),
and Inter-Token Latency (ITL) serving as the primary performance
benchmarks. Additionally, unlike the static nature of training,
inference must robustly handle dynamic batch sizes and variable
input/output sequence lengths.**  **
Recently, the disaggregation of prefill and decoding nodes has proven to
be a highly efficient architecture. **Point-to-Point (P2P)** primitives
are naturally suited for transferring **Key-Value (KV) caches** between
these distinct server roles. In our experience, to simplify
infrastructure complexity, we generally avoid cross-node parallel
computing for inference, relying instead on high-speed intra-node
(scale-up) networking. A notable exception is the adoption of **Ring
Context Parallelism** (Ring CP), which may be required to support
extremely long context windows.

## Scope of the paper

To achieve optimal performance, the software stack must be seamlessly
integrated with both the underlying hardware and the AI network
topology. LLM frameworks, such as PyTorch, orchestrate the parallel
computing algorithms for the training and inference scenarios described
above. These frameworks must interface tightly with collective
communication libraries—specifically the NVIDIA Collective Communication
Library (NCCL) or the Habana Collective Communication Library (HCCL). In
turn, these libraries must be optimized for the physical network layer,
utilizing high-speed scale-up technologies (e.g., NVLink/NVSwitch or
Gaudi’s All-to-All RoCE) and scale-out interconnects (e.g., InfiniBand
or RoCEv2).**  **
In this paper, we focus primarily on detailing the technical
architecture of the Intel Gaudi AI network solution, utilizing the
NVIDIA networking stack as a comparative reference. All analysis is
based on publicly available information and our working experience.
Please note that this paper focuses on architectural comparisons and
will not present specific performance benchmarks for any solution.

## Intel Gaudi AI Accelerate and integrated RoCE Network Engine

Intel delivers a full suite of cost-effective, scalable, and
high-performance computing and networking solutions optimized for
distributed parallel training and inference scenarios in enterprise AI
environments. Intel® Gaudi® AI Accelerators, tailored for distributed
parallel training workloads, feature a heterogeneous architecture
comprising a cluster of fully programmable VLIW SIMD Tensor Processing
Cores (TPCs) and a configurable Matrix Math Engine (MME), along with
onboard HBM2E memory and local SRAM. The MME is designed for GEMM
operations (General Matrix Multiply), which are tailored for Transformer
linear operations such as Attention and Feed-Forward Networks (FFN). The
TPC is optimized for non-linear operations like Activation, SoftMax, and
Layer Normalization.

As the first AI accelerator featuring built-in RoCEv2 engines on-chip,
Gaudi delivers unified scaling via standard Ethernet switches. Its
three-Ply network topology supports flexible cluster scaling—from 2
worker nodes (16 accelerators) up to 512 nodes (4,096
accelerators)—addressing diverse workload requirements. This provides an
affordable and reliable AI network solution for parallel computing,
supporting Transformer-based LLM training and inference scenarios. These
Gaudi computing and networking resources have been provisioned on
OpenShift/Kubernetes using OpenShift/Kubernetes Operator technology.
Parallel training algorithms, together with the Habana Collective
Communication Library (HCCL), have been enabled and integrated into the
Gaudi software stack, which is seamlessly provisioned with Red Hat
OpenShift AI. See details in [LLM Post‐Training Solution with Intel
Enterprise AI Foundation for
OpenShift](https://github.com/intel/intel-technology-enabling-for-openshift/wiki/RoCE-Networking%E2%80%90Based-LLM-Post%E2%80%90Training-Solution-with-Intel-Enterprise-AI-Foundation-for-OpenShift).

In this paper, we focus on introducing the full-stack solution of the
Intel Gaudi Accelerator-based AI network and offer a deep dive into HCCL
and related AI network technologies, such as the 3-rails topology and
RoCE networking.

The paper will mainly focus on the Gaudi 3 Accelerator. It features two
compute dies, which together contain 8 MME engines, 64 TPC engines, and
24x 200 Gbps RDMA NIC ports. In addition, a total of 8 HBM2e chips
comprise 128 GB of unified High Bandwidth Memory (HBM). The accelerator
excels at training and inference with 1.8 PFlops of FP8 and BF16
compute, 128 GB of HBM2e memory capacity, and 3.7 TB/s of HBM bandwidth.

<div align="center">
  <img src="https://raw.githubusercontent.com/uMartinXu/intel-technology-enabling-for-openshift/main/docs/images/Gaudi_3_Architecture.png" 
       width="500" 
       alt="Gaudi 3 Architecture" />
  <p><b>Gaudi 3 Architecture</b></p>
</div>

To facilitate understanding, we compare the GPU and Gaudi AI accelerator
computing architectures in the appendix.

Gaudi is the first AI accelerator on the market to feature built-in
on-chip RoCEv2 engines.

**1. Elimination of the PCIe Bottleneck for Scale-out Network**  
Unlike GPU architectures that rely on discrete NICs (e.g., NVIDIA with Mellanox), Gaudi integrates RDMA over Converged Ethernet (RoCEv2) engines directly onto the accelerator die. In discrete setups, data must traverse the PCIe bus, contending with storage (NVMe) traffic and incurring protocol overhead—even with optimizations like GPUDirect. Gaudi’s on-chip design allows massive AI data streams to move directly between the Network Engines and Compute Units (TPC/MME) via internal DMA channels. This completely bypasses the PCIe bus, delivering high bandwidth with low, deterministic latency critical for the synchronization required in parallel computing.
<img width="959" height="123" alt="image" src="https://github.com/user-attachments/assets/1a4fe2b8-26cd-455b-97e5-16191fea7ded" />

** PCIe Read Write Asymmetry Issue **

From the diagram Intel Gaudi AI Platform with Built-in RoCE_v2 below, after the initialization of the GPU network by HCCL and feeding the model and data stream from NVMe and front-end host network, the Collective Communication messages for training and inference will only be transported in the built-in RoCE-engine network and bypassing the PCIe bus. Only send back the result to the CPU or save it into MVMe storage.

This built-in RDMA engine with GPU eliminated the unidirectional flows limitation from GPUDirect RDMA over PCI-e READ/WRTE operations when RDMA Nic -> GPU using PCI-e Write performance is much better than the RDMA NiC <- GPU using PCI-e READ. And of course, if NIC and GPU are under different NUMA, and using UPI/InfiniFabric things will be even worse.[]

**2. Unified "Single-Fabric" Architecture**  
Gaudi uniquely utilizes standard Ethernet for both scale-up
(communication within the server) and scale-out (communication between
servers). This eliminates the need for bifurcated networks (e.g.,
proprietary NVLink inside the node vs. InfiniBand outside). By
flattening the network hierarchy, users can deploy a single, consistent
set of monitoring tools, congestion control mechanisms, and
load-balancing strategies across the entire cluster.

**3. Open Standards and Ecosystem Compatibility**  
Because the physical layer is standard Ethernet and the software stack
supports the IBverbs API, the solution is highly compatible with
existing HPC/AI software ecosystems. Data centers can utilize standard
commodity Ethernet switches and cabling (QSFP-DD/OSFP) rather than
expensive, proprietary switching infrastructure.

**4. Optimized Total Cost Owner (TCO) and Energy Efficiency**  
By integrating the NICs and removing the need for external PCIe switches
and discrete network cards, the Gaudi architecture significantly reduces
the server Bill of Materials (CapEx) and power consumption. This results
in a highly affordable, energy-efficient solution that is purpose-built
for the massive scale demands of Large Language Model (LLM) training and
inference.

Although using the built-in RoCEv2 network engine provides an affordable
and open solution, it is not without trade-offs. Several challenges must
be overcome:

**1. Scale-Up Limitations and Mitigation Strategies**  
The Gaudi scale-up architecture relies on RoCE-v2 network transport,
which fundamentally differs from the memory-semantic interconnects used
by NVIDIA (NVLink), AMD (Infinity Fabric), and the emerging UALink
standard. While these competing technologies allow devices to access
unified memory via direct Load/Store/Atomic instructions, RoCEv2 relies
on packet-based message passing. Even with hardware-offloaded packing
and unpacking, the protocol overhead introduces latency that makes
RoCE-v2 performance lower than memory-bus-like interconnects,
particularly for fine-grained synchronization and small data transfers.
To mitigate this impact, software-level optimizations are critical.
These include utilizing dedicated Queue Pairs (QPs) specifically for
small control messages and leveraging the chip’s direct all-to-all
topology to minimize latency. These optimization techniques are detailed
in the following sections.

**2. Complexity of the Integrated Network Stack**  
Implementing a fully integrated on-chip networking engine introduces
significant challenges in delivering a stable and developer-friendly
API. Unlike discrete solutions where the network stack is distinct from
the accelerator, the Gaudi architecture requires a tightly coupled
software stack. This creates complexity in abstracting the underlying
RDMA operations while maintaining the high reliability and ease of use
expected by AI developers.

**3. Extensibility for Future Interconnects**  
Furthermore, the software architecture must remain extensible to support
emerging standards like UALink and discrete network configurations.
However, the implementation details for these future heterogeneous
interconnects are outside the scope of this paper.

### Intel Gaudi Network Configuration

**Scale-Up Connectivity (Intra-Node)**  
For every Gaudi 3 accelerator, **21x 200 Gbps RDMA NIC ports** are
dedicated to connecting with the seven other accelerators within the
same node, establishing a full All-to-All RDMA over Converged Ethernet
(RoCEv2) scale-up network. Architecturally, this utilizes 3 ports per
peer connection (21 ports / 7 peers = 3 ports), illustrated by the light
blue lines in the diagram below. This configuration delivers a
theoretical peak scale-up bandwidth of **525 GB/s** (21 × 200 Gbps)
unidirectional per accelerator.

**Scale-Out Connectivity (Inter-Node)**  
The remaining **3x 200 Gbps RDMA NIC ports** (shown as black lines) are
bundled physically into OSFP connectors (typically 4x 200Gbps
interfaces, shown as the purple line below). These OSFP links connect to
Leaf/Top-of-Rack (ToR) switches, which then uplink to Spine/Core
switches to form the data center fabric. The scale-out bandwidth for a
single Gaudi 3 accelerator is **75 GB/s** (3 × 200 Gbps). Consequently,
to fully utilize the scale-out capacity of a standard 8-card node, the
aggregate peak bandwidth reaches **600 GB/s** (8 × 75 GB/s).

<div align="center">
  <img src="https://raw.githubusercontent.com/uMartinXu/intel-technology-enabling-for-openshift/main/docs/images/Intel_Gaudi_Scale_Out_and_Scale_Up_AI_Network.png" 
       width="700" 
       alt="Intel Gaudi Scale-Out and Scale-Up AI Network" />
  <p><b>Intel Gaudi Scale-Out and Scale-Up AI Network</b></p>
</div>

The **Habana Collective Communication Library (HCCL)** manages these
connections, employing optimized algorithms to ensure that both scale-up
and scale-out networks are fully utilized and able to sustain peak
bandwidth.

### Intel 3 Ply RoCE v2 Scale-out AI Network Topology

While the connectivity described above outlines the conceptual
configuration, we utilizes a **3-Ply topology** based on the RoCEv2
protocol.

To maximize the efficiency of the three scale-out ports per accelerator,
the 3-Ply network topology segregates traffic into three independent
networks (conceptually illustrated as **red, yellow, and blue** planes).
Each ply connects GPUs in different servers via switches dedicated to
that specific ply. This topology delivers multiple architectural
benefits:

<div align="center">
  <img src="https://github.com/intel/intel-technology-enabling-for-openshift/blob/main/docs/images/gaudinet_image.png" alt="Three-ply Gaudi RoCE-v2 Network Topology" width=600>
  <p><b>Three-ply Gaudi RoCE-v2 Network Topology</b></p>
</div>

- **Congestion Control:** Segregating traffic helps mitigate potential
  network congestion during Collective Communication primitives, such as
  All-Reduce. This is particularly important for RoCE networks, which
  rely on Ethernet flow control rather than the native credit-based
  mechanisms found in InfiniBand.

- **Network Resilience:** The 3-Ply architecture inherently supports
  fault tolerance. A failure in a network port or switch within one ply
  does not impact traffic in the other two plys. Furthermore, Gaudi 3
  supports **Queue Pair (QP) Migration**, allowing the system to
  seamlessly move traffic from a compromised ply to a healthy one. This
  ensures that training and inference jobs continue without
  interruption, significantly enhancing overall network resilience.

- **Load Balance:** By utilizing a 3-ply network topology, HCCL naturally balances traffic across three independent networks via its scale-out RoCE NICs. This architecture resolves the throughput dilemma typically seen in collective communication: when per-channel chunk sizes fall below the 512 KiB FIFO buffer size, NIC transports send under-utilized buffers, degrading performance—particularly when multiple Queue Pairs (QPs) are used for ECMP[5]. Although libraries like NCCL attempt to fix this by reducing nChannels for small messages, this reduction limits QP scaling and degrades E-ECMP[6] efficiency. The 3-ply topology mitigates this trade-off by ensuring high utilization and effective load balancing across separate network planes.  

- **Cost and Cabling Efficiency:** Building a non-blocking network for
  thousands of GPUs typically requires massive, expensive, chassis-based
  core switches. The 3-Ply approach allows data centers to build the
  network using smaller, fixed-form-factor commodity switches. Deploying
  three parallel fabrics of "small" switches is often more economical
  and easier to cool and power than relying on fewer monolithic chassis
  switches.

**Implementation Challenges and Solutions**  
While the architecture described above offers significant benefits for
LLM training and inference, it entails implementation complexity and not
"free."

- **Congestion Management:** Effective congestion control relies on the
  proper design of Collective Communication traffic load balancing
  across the 3-Ply network. The load balancing features within HCCL
  provide the necessary logic to distribute traffic efficiently.

- **Fault Tolerance:** Achieving seamless fault tolerance requires
  full-stack implementation, involving HCCL, extensions to the RDMA API,
  Kernel Drivers, and the RoCE hardware engine itself. We will introduce
  it in detail in the sections below

- **Network Configuration Complexity:** While using multiple small
  switches is more economical, it increases the complexity of network
  configuration. To address this, the **Intel Network Operator** has
  been implemented to automate the configure process.

All features mentioned above must be achieved through the seamless
integration of hardware and software, which we will detail in the
following sections.

### Reference Platforms 

Meta’s **Grand Teton** platform is a prime reference platform using
massive scale RoCE-based AI network used for large-scale LLM training.
We have drawn significant insights from such architectures, particularly
regarding congestion control strategies. We can compare the platform
using GPUs and discrete RoCE NICs to platform using Guadi cards and
built in RoCE engines. Which are demonstrated as below diagrams. Using
the RoCE-v2 builtin Network Engine, the 8 400G RDMA NIC can be removed
from a Node. And deeply simplified the platform. And reducing the
traffic competition on a PCIe switch. The unified RDMA (RoCE) NIC
interface for scale-up and scale-out also simplify the network hardware
and software interface. Be notes. The Guadi AI Platform with Built in
RoCE v2 Network diagram is just the reference platform used to compared
with the discrete NIC solution.

<div align="center">
  <img src="https://raw.githubusercontent.com/uMartinXu/intel-technology-enabling-for-openshift/main/docs/images/grand_teton_platform.png" 
       width="600" 
       alt="Grand Teton Platform Diagram" />
  <p><b>Grand Teton Platform</b></p>
</div>

## Intel Gaudi AI Network Hardware and Software Stack Overview

To achieve the best performance, we have applied the seamless software-hardware optimization strategy. The full-stack software is specifically optimized for the hardware with reference to the mainstream networking hardware and software solutions as mentioned above.  

<!-- Bottom Images Section - Stacked Vertically -->
<table align="center">
  <!-- First Image: Platform -->
  <tr>
    <td align="center">
      <img src="https://raw.githubusercontent.com/uMartinXu/intel-technology-enabling-for-openshift/main/docs/images/Guadi_AI_Platform_with_Built_in_RoCE_v2_Network.png" width="65%" alt="Intel Gaudi AI Platform with Built-in RoCE v2 Network" />
      <br />
      <b>Intel Gaudi AI Platform with Built-in RoCE v2</b>
    </td>
  </tr>
  <!-- Second Image: Software Stack -->
  <tr>
    <td align="center">
      <img src="https://raw.githubusercontent.com/uMartinXu/intel-technology-enabling-for-openshift/main/docs/images/Intel_Gaudi_AI_Networking_Software_Stack.png" width="85%" alt="Intel Gaudi AI Networking Software Stack" />
      <br />
      <b>Intel Gaudi AI Networking Software Stack</b>
    </td>
  </tr>
</table>

**The Core: Habana Collective Communications Library (HCCL)**

The core of the Gaudi network stack is the **Habana Collective
Communications Library (HCCL)**. Functionally analogous to NVIDIA's
NCCL, HCCL provide industry-standard collective communication
primitives essential for parallel computing algorithms such as Data
Parallelism (DP), Tensor Parallelism (TP), and Pipeline Parallelism
(PP). These primitives are critical for both LLM training and
distributed inference scenarios.

HCCL is specifically tailored for Gaudi’s compute accelerators and its
native integrated RoCE networking engines. Recently, its capabilities
were expanded to include:

- **Discrete Network Card Support:** Enabling the use of standard
  Ethernet NICs for scale-out networking, operating independently of the
  integrated Gaudi network engines.

- **Rack Scale-Up Support:** Enhancing topology awareness for
  large-scale, rack-level clusters.

**Low-Level Communication and Driver Interaction**

HCCL interfaces with the hardware via the standard **IB Verbs API**,
enhanced by a **Gaudi direct verb API extension**. This extension
exposes unique hardware features, such as Queue Pair (QP) migration for
advanced fault tolerance in Gaudi 3 systems and complex 3-ply network
topologies.

The software stack implements this support through:

- The **hlb_ib kernel driver**, which manages the Gadi RDMA-capable
  network Engines.

- The user pace **hld_provider** (an RDMA-core provider), which
  translates Verbs API calls for the hardware.

The primary function of this path is to configure RoCE network
connections using QP Verbs and to build collective communication graphs
by mapping them to low-level SynapseAI operations executed directly on
the Gaudi hardware.

**Benchmarking and Performance Validation**

Several benchmarks and tools are used to validate the stack:

- **HCCL Demo:** A utility for testing the function and performance of
  collective communication primitives. It is a critical tool for
  debugging and benchmarking the entire network stack, from HCCL down to
  the hardware and network.

- **GenAI-perf / LLM-perf:** Benchmarking tools used to measure the
  inference performance of LLM models running on engines like vLLM.

**Standard Ethernet Path and Network Management**

The Gaudi platform utilizes **RoCE v2**, which ensures compatibility
with standard Ethernet networking tools (ethtool, ping, ip). These tools
are leveraged by the Network Operator for automated configuration and
management of the scale-out fabric.

The **hlb_eth driver** is intentionally lightweight; its primary role is
managing the Ethernet interface for IP address configuration, routing,
and ICMP-based network control. Since high-performance AI data traffic
bypasses the kernel's TCP/IP stack via RDMA, a full-featured,
performance-tuned Ethernet data path is unnecessary. For scale-up
network, a zero-configuration feature is implemented within HCCL, making
the RoCE v2 devices for scale up are transparent to users.

**Kernel Driver Architecture and Upstreaming**

A key architectural challenge for Gaudi, as an AI accelerator with
integrated networking, was aligning its driver model with the Linux
kernel's distinct subsystems: accel for compute, IB for RDMA,
and net for Ethernet, all originating from a single PCI device.

Significant effort has been dedicated to collaborating with the upstream
kernel community to define the correct driver architecture. In the
interim, before full upstream integration, Gaudi utilizes **Out-of-Tree
(OOT) kernel modules**. These modules are managed by operators like
the **Kernel Module Management (KMM) operator** to provision the
necessary accel, IB, and net devices for the Gaudi Synapse AI stack.

**Enterprise Integration**

This entire software stack is integrated into solutions like the **Intel
Enterprise AI Foundation for OpenShift**, providing a robust, managed
platform for enterprise AI deployments.

## A Deep Dive into RDMA (RoCE‐v2) Networking

As previously discussed, the Intel® Gaudi® AI Platform utilizes an
integrated RoCE-v2 engine to provide a unified RDMA networking fabric,
supporting both scale-up and scale-out AI network. Effectively
optimizing the Gaudi network stack—specifically the Habana Collective
Communications Library (HCCL), RDMA-core, and the Linux kernel
InfiniBand subsystem—requires a deep mastery of RDMA technologies. To
support this, we have authored a technical paper, *“[A Deep Dive into
RDMA (RoCE-v2) Networking for Intel Enterprise AI Foundation for
OpenShift](https://github.com/intel/intel-technology-enabling-for-openshift/wiki/A-Deep-Dive-into-RDMA-(RoCE%E2%80%90v2)-Networking-for-Intel-Enterprise-AI-Foundation-for-OpenShift).\[\]”* This
paper serves as an ideal starting point for understanding these core
technologies and shares our hands-on experience in enabling AI
networking for the Intel Enterprise AI platform on OpenShift.

## HCCL

To Be Added

## HCCL Demo

To Be Added

## Drivers

To Be Added

## Summary

To Be Added

## Reference

[Intel® Enterprise AI Foundation for OpenShift*](https://github.com/uMartinXu/intel-technology-enabling-for-openshift#overview)
1.  [Attention is all you need](https://arxiv.org/abs/1706.03762)

2.  [The Ultra-Scale Playbook: Training LLMs on GPU
    Clusters](https://huggingface.co/spaces/weege007/ultrascale-playbook)

3.  [A Deep Dive into RDMA (RoCE-v2) Networking for Intel Enterprise
    AI Foundation for
    OpenShift](https://github.com/intel/intel-technology-enabling-for-openshift/wiki/A-Deep-Dive-into-RDMA-(RoCE%E2%80%90v2)-Networking-for-Intel-Enterprise-AI-Foundation-for-OpenShift)

4. [NCCL GitHub Issue #578: Ring AllReduce performance discrepancy](https://github.com/NVIDIA/nccl/issues/578)

5. [Demystifying NCCL: An In-depth Analysis of GPU Communication Protocols and Algorithms](https://arxiv.org/abs/2507.04786)

6. [RDMAoverEthernet for Distributed AI Training at Meta Scale](https://cs.stanford.edu/~keithw/sigcomm2024/sigcomm24-final246-acmpaginated.pdf)