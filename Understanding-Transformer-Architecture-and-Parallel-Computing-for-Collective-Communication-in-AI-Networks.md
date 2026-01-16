## Introduction

Unlike traditional TCP/IP networks designed for the World Wide Web or
standard data center intranets, AI networks are specifically engineered
to support the high-speed, low-latency requirements of Large Language
Model (LLM) training and inference. The data flow patterns in AI
workloads differ significantly from conventional internet traffic. To
meet these demands, AI network capabilities are exposed to upper-layer
frameworks—such as PyTorch and TensorFlow—via specialized Collective
Communication Libraries (CCLs). These libraries facilitate the parallel
computing requirements necessary to coordinate and synchronize thousands
of GPUs or AI accelerators working in tandem.

Currently, foundational knowledge regarding LLM Transformer
architectures, parallel computing, and CCLs is scattered across
disparate research papers, technical blogs, and hardware specifications.
Drawing on our experience with the Intel Enterprise AI Foundation for
OpenShift, this paper integrates these critical concepts. Our goal is to
provide a comprehensive resource for those innovating, designing, and
optimizing AI network infrastructures.

This paper establishes a foundation by clarifying LLM data stream
concepts that are often inconsistently defined in the industry. Using
GPT-3 as a primary example, we introduce the "decoder-only" Transformer
architecture, followed by an analysis of modern Mixture-of-Experts (MoE)
models like DeepSeek. Finally, we provide a deep dive into the parallel
computing algorithms that form the core of AI networking. For those
working on Intel Enterprise AI, a consolidated understanding of these
fields is essential; this paper serves as your entry point.

## Transformer Architecture and Large Language Model (LLM) Data Stream

In This paper, we will focus on the Decoder only Transformer based Large
Language Model (LLM). Which is widely used by the modern commercial
close and opensource LLM. Before we

<div align="center">
  <img src="https://raw.githubusercontent.com/uMartinXu/intel-technology-enabling-for-openshift/main/docs/images/LLM_data_stream.png" 
       width="600" 
       alt="LLM Data Stream" />
  <p><b>LLM Data Stream</b></p>
</div>

introduce Parallel Computing and Collective Communication, we need first
briefly introduce the LLM data stream and Transformer Architecture.

**LLM Data Stream**

**(h): Hidden Dimension/Model dimension / Embedding dimension
d<sub>model</sub>:** The size of the vector representation for each
token. In the original “Attention is all you need” paper
d<sub>model</sub> is 512, **GPT-3 175B** d<sub>model</sub> is 12K.
d<sub>embed</sub> is also used as the same value with d<sub>model</sub>
in the embedding stage.

**(s): Sequence Dimension: It** is the length of each sequence (e.g.,
512 tokens per sentence).

**(b)Batch Dimension:** Number of sequences processed in parallel
**(**e.g., 32 sequencies**).**

**Transformer Architecture & LLM Weights**

We can use ChatGPT-3 175 B as an example to help us understand the LLM
weights(Parameters) and architecture.

Weights and Parameters are the same concept for LLM in this paper.

<div align="center">
  <img src="https://raw.githubusercontent.com/uMartinXu/intel-technology-enabling-for-openshift/main/docs/images/GPT_3_175B_Transformer_LLM_Parameters_Breakdown.png" 
       width="1000" 
       alt="GPT_3_175B_Transformer_LLM_Parameters_Breakdown" />
  <p><b>GPT-3 175B Transformer LLM Parameters Breakdown</b></p>
</div>

Above diagram is the detailed technical breakdown of the architecture
and weight count of Chat **GPT-3- 175B**. In the top right, you see the
sum of all these calculations: **175,181,291,520**.

This confirms that the "175B" figure often cited for GPT-3 isn't an
arbitrary number; it is the specific result of multiplying the model's
width, depth, and vocabulary size across standard Transformer blocks.

Let’s start from explain the key Variables.

- $`n_{vocab}`$ (50,257): The size of the vocabulary

- $`d_{embed}`$(12,288): we already introduced above

- $`n_{layers}`$ (96): each layer composed of a Masked Multi-Head
  Attention and a Feed Forward Neural Network

- $`n_{heads}`$(96): The number of "attention heads." This allows the
  model to focus on 96 different aspects of the text simultaneously.

We can use the weight count break down to understand the decoder only
Transformer architecture.

1.  **Embedding:** Converts input text into the tokens. Weights Number =
    n<sub>vocab</sub> \* d<sub>embed</sub>

2.  **Unembedding:** Converts the final numeric vectors back into
    probabilities for the next word. Weights Number = n<sub>vocab</sub>
    \* d<sub>embed</sub>

3.  **The Attention Mechanism:** building the Context for the sequence
    composed of tokens showed in above LLM data stream. according to

$$
\text{Attention}(Q, K, V) = \text{softmax}\left( \frac{QK^{T}}{\sqrt{d_{k}}} \right)V
$$

and Multi-Head Attention mechanism.

In each head, Matrix W<sub>k</sub> W<sub>q</sub> W<sub>V</sub> are used
to down_project and abstract the d<sub>model</sub> token to
d<sub>query</sub> d<sub>key</sub> and d<sub>value</sub> through linear
translation, and then do the attention operation simultaneously in each
head and then use the W<sub>output</sub> to up_project the output token
to the original d<sub>embed</sub> size followed by the reduce operation
with all of the 96 heads. Since there are 96 layers, the final weighers
count for Matrices W<sub>k</sub> W<sub>q</sub> W<sub>V</sub> are
d<sub>query</sub>/d<sub>key</sub> /d<sub>value</sub> \* $`n_{heads}`$ \*
$`n_{layers}`$ normally d<sub>query</sub> = d<sub>key</sub> =
d<sub>value,</sub> d<sub>query</sub> . Be notes in each head on each
layer there are different Matrices W<sub>k</sub> W<sub>q</sub>
W<sub>V</sub> W<sub>out,</sub> and each Matrix needs to be trained. So,
in above example, with 96 layers and 96 heads, so there are 96 \* 96
W<sub>k</sub> W<sub>q</sub> W<sub>V</sub> W<sub>out</sub> Matrices.

4.  **Feed-Forward Networks** (or Multi-Layer Perceptrons) is used to
    abstract the knowledge saved in the Network. The FFN operation can
    be described as

``` math
FFN(x) = Activation\left( xW_{\text{up}} \right)W_{\text{down}}
```
``` math
Activation(x) = \ GELU(x)\ or RELU(x)
```
- **In GPT-3 the Up-projection** Expands the token after attention
  operation from the d<sub>embed</sub> =12k to a larger layer size
  n<sub>neuron</sub> = 48k—usually 4x the d<sub>embed</sub> size. So,
  the up project weights number is n<sub>neuron \*</sub> d<sub>embed
  \*</sub> n<sub>layers</sub>.

- **GELU is used by GPT-3. It is** a smoother curve that allows a small
  amount of negative information to pass through and improving learning
  stability.

- **Down-projection** then compresses it back down to 12k. the down
  project weights number is d<sub>embed \*</sub> n<sub>neuron \*</sub>
  n<sub>layers</sub>

> Nowadays, Mixture of Experts (MoE) is used as the standard in
> Transformer based model in FFN. Instead of activating all model
> parameters for every input, MoE models have multiple "expert"
> sub-networks (small feed-forward networks) and a routing mechanism
> that selects only a few relevant experts per token. We will introduce
> MoE in Expert Parallelism (EP).

5.  **Layer Normalization** is crucial in Transformers for stable and
    efficient training. It normalizes activations per token (not batch),
    making it ideal for sequential data like text. It will not introduce
    extra weights. We will introduce it in Sequence Parallelism (SP)

## Challenges for LLM Training and Inferencing workloads
The two LLM usage scenarios are Training and Inferencing. Both scenarios
are heavily dependent on the Model Parallel Computing on GPUs
(Accelerators) and Collective Communication to sync the parallel
computing result among these GPUs

To make the following introduction easy, we will use GPU in this paper.
Only talking about the specific Accelerators like Intel Gaudi, or Google
TPU, we will use Accelerator.

To Train a modern LLM, Thousands of GPUs will be used. The Parallel
Computing supported by the Communications technology called Collective
Communications must be used with the underneath High speed and low
latency Networking. we call it as the **AI network**. Although, many of
the AI network technologies derives from the traditional TCP/IP and
ethernet based networking for Internet and Data Center, AI network is
quite different at many aspects. Which mainly focus on the LLM Training
and inference usage based on Transformer architecture. Normally the
traditional network needs to cooperate with the AI networking for GPU
out of band communication and orchestration and handle the traditional
Internet and data center data communication. In the paper we call this
traditional network as **Host networking**. To **design, implement,
optimize, tunning and maintain** an AI infrastructure composed of GPUs,
CPUs, the high-speed AI network, Host network, and Storage system, as
well as the related system software stack, we must fully understand the
Parallel Computing & Collective Communication Technologies.

<div align="center">
  <img src="https://raw.githubusercontent.com/uMartinXu/intel-technology-enabling-for-openshift/main/docs/images/Transformer_Model_Training_Process.png" 
       width="600" 
       alt="Transformer Model Training Process" />
  <p><b>Transformer Model Training Process</b></p>
</div>

For the training scenario, normally includes below 3 steps

1.  **Forward Pass**: passes inputs through the model to yield the
    outputs

2.  **Backward Pass**: compute the gradients

3.  **Optimization Pass**: update the parameters with the gradients

Obviously, the Inference is the first step of the training process

To have an intuition feeling, lets continue to use the above GPT-3- 17B
as an example to explain the training process.

The weight number is 17B we represent it as $`\Psi`$ /psaɪ/ and we use
half precision; i.e., BF16/FP16, in training scenario the memory
breakdown is

- the **original Model weights** occupy **2** $`\mathbf{\Psi}`$ **= 34
  GB memory**

- The **gradient size** is also **2** $`\mathbf{\Psi}`$ **= 34 GB
  memory**.

- Using Adam optimization algorithm with FP32 Master Weights, FP32
  Momentum, FP32 Variance, the **optimization states** size is 12
  $`\mathbf{\Psi}`$ **= 204 GB memory.**

- **Activations size (Forward Pass) depends on the d<sub>model,</sub>
  Sequence** Size, and Batch Size, and the up projection will expend the
  Token. Roughly, Without checkpointing **340-680 GB memory** needed

So with above real GPT-3 example, it is impossible to use single GPU to
handle the training and inference usage.

1.  **Memory usage:** Make sure the training or inference step fit in
    memory

2.  **Compute efficiency:** Reduce time on data transfers
    synchronization and other GPUs working synchronization.

3.  **Communication overhead:** Minimize the communication overhead by
    proper design, implement and optimize the Collective Communication
    algorithm, AI network topology and make it work seamlessly and high
    efficiently with the proper Parallel Computing Algorithm. This is
    the main purpose of this paper.

Now it is the time to introduce the Parallel Computing and Collective
Communication.

## Parallel Computing and Collective Communication.

The Parallel Computing and the Collective Communication are the key
technologies helping us coordinate thousands of GPU to resolve above
challenges.

**Data Parallelism** splits the LLM Data Stream from the batch dimension
into micro-batches and runs forward and backward passes on different
micro-batches to calculate different gradients on each GPU, and then
uses an operation called “all-reduce” to get the average of the
gradients in the backward passes. The Deep Speed Zero Redundancy
Optimizer (**Zero**) and Pytorch navtive **Fully Sharded Data
Parallelism** (FSDP) technology is used to implement DP. Obviously, only
spitting the batch dimension can not fit the model into a single GPU.
**Zero1** provides memory usage solution by **splitting the optimization
states**, Zero2 can **split the gradient,** except for optimization
states, and gradient, Zero3 also **splits the weights**. FSDP uses the
same DP technology we Zero. Let’s uses Zero3 technology as an example to
introduce the DP and Collective Communication.

In forward or backward pass, since the weights of the model are split
and distributed on different GPU. The **All-gather** Collective
Communication primitive is used to gather the weights from all the GPUs,
after the weights in a specific layer used, the gathered weights will be
flushed right away to same the memory.

<div align="center">
  <img src="https://raw.githubusercontent.com/uMartinXu/intel-technology-enabling-for-openshift/main/docs/images/Zero_Forward_Pass.png" 
       width="800" 
       alt="Zero Forward Pass" />
  <p><b>Zero Forward Pass</b></p>
</div>

To calculate the gradients in the backward pass and Reduce-Scatter
Collective Communication primitive is used to fetch the gradients from
all the other GPUs and calculated the part of the gradient and optimize
state to update the weights saved on the specific GPU.

<div align="center">
  <img src="https://raw.githubusercontent.com/uMartinXu/intel-technology-enabling-for-openshift/main/docs/images/Zero_Backward_Pass.png" 
       width="800" 
       alt="Zero Backward Pass" />
  <p><b>Zero Backward Pass</b></p>
</div>

We can decrease the Communication overhead and increase the compute
efficiency by overlapping the All-gather communication on layer n with
forward pass computing on layer n-1 or overlapping the back forward pass
computing on layer n with the All-gather communication on layer n-1.

**Tensor Parallelism**

DP and Zero can be used to split weights, gradient and optimization
state, but can’t handle the activation size. **Tensor Parallelism** can
be used to split the activation size**.** The idea underneath is to
split the along the hidden dimension. Since both $`Attention(Q,K,V)`$
and $`FFN(x)`$ operation can be represented as Matrix multiplication

``` math
Z = \ X{\  \times \ W}_{1} \times W_{2}
```

is the input token vector for Attention, X W<sub>1</sub> can be matrix
Wq, W<sub>k,</sub> or W<sub>v</sub> and W<sub>2</sub> is matrix
W<sub>out</sub>. For FFN, W<sub>1</sub> is the Up-projection matrix, and
W<sub>2</sub> is the Down-projection matrix.

*Since*

``` math
Y = \ X\  \times W_{1}\  = \ X\ \ \left\lbrack W_{11}\ \ W_{12}\cdots \right\rbrack = \ \left\lbrack XW_{11}\ \ XW_{12}\cdots \right\rbrack = \ \left\lbrack Y_{1}\ Y_{2}\cdots \right\rbrack
```

*And*

``` math
Z = \ Y\  \times \ W_{2}\  = \ \left\lbrack Y_{1}\ Y_{2}\cdots \right\rbrack\begin{bmatrix}
W_{21} \\
W_{22} \\
 \vdots 
\end{bmatrix} = \ \sum_{i = 1}^{n}{Y_{i}{\ W}_{2i}}
```

*So*

``` math
Z = X{\  \times \ W}_{1} \times W_{2} = \ X\ \left\lbrack W_{11\ }\ W_{12\ }\cdots \right\rbrack\begin{bmatrix}
W_{21} \\
W_{22\ \ } \\
 \vdots 
\end{bmatrix} = \ \left\lbrack XW_{11\ \ }XW_{12\ \ }\cdots \right\rbrack\begin{bmatrix}
W_{21} \\
W_{22\ \ } \\
 \vdots 
\end{bmatrix} = \sum_{i = 1}^{n}{XW_{1i}{\ W}_{2i}}
```

Obviously, we can vertically cut the W<sub>1</sub> Matrices and then
horizontally cut the W<sub>2</sub> matrices and each GPU calculates
$`X\  \times {\ W}_{1i}{\times \ W}_{2i}`$, and then do the
**AllReduce** Collective Communication primitive to calculate
$`\sum_{i = 1}^{n}{XW_{1i}{\ W}_{2i}}`$ and get the final result.

The diagram below, Matrix W<sub>k</sub> W<sub>q</sub>, W<sub>v</sub> and
Output Matrix W<sub>Out</sub> are horizontally cut into two parts as
“V<sub>1</sub> Q<sub>1</sub> K<sub>1</sub> O<sub>1</sub>” on GPU1 and
“V<sub>2</sub> Q<sub>2</sub> V<sub>2</sub> O<sub>2</sub>” on GPU2. And
each GPU can parallelly compute its attention. It just implement the
multi-head attention. So, the TP naturally align with the Muti-head
attention defined in the original Attention is all you need paper.

<div align="center">
  <img src="https://raw.githubusercontent.com/uMartinXu/intel-technology-enabling-for-openshift/main/docs/images/Tensor_Parallelism.png" 
       width="800" 
       alt="Tensor Parallelism" />
  <p><b>Tensor Parallelism</b></p>
</div>

**Sequence Parallelism (SP)** can be thought as part of TP, and used to
parallelly computing the Layer normalize operation, since it needs all
the Hidden dimension after each Attention and FFN operation. We can
split along the Sequence Dimension, So the AllReduce operation can be
simplified as the ReduceScatter Collective Communication primitive along
the sequence dimension, and then do the normalize on each GPU
parallelly, and after that do a AllGather Collective Communication
primitive to sync all the GPUs.

<div align="center">
  <img src="https://raw.githubusercontent.com/uMartinXu/intel-technology-enabling-for-openshift/main/docs/images/Sequence_Parallelism.png" 
       width="300" 
       alt="Sequence Parallelism" />
  <p><b>Sequence Parallelism</b></p>
</div>

**Initial LayerNorm layer (SP region)**

- Input tensors *X1\** and *X2\** $`\left( b,s/2,h \right)`$ enter,
  already split across the sequence dimension.

- Each GPU computes LayerNorm independently on its sequence chunk,
  giving *Y1\** and *Y2\**.

**First transition (SP → TP)**

- *g* operation (all-gather) combines *Y1* and *Y2* back to full
  sequence length.

- Restores *Y* $`\left( b,s,h \right)`$ since column-linear layers need
  the full hidden dimension $`h`$.

**First linear layer (TP region)**

- *A1* and *A2* are column-linear layers, so they split *Y* along the
  hidden dimension.

- GELU is applied independently on each GPU.

- *Z1\** and *Z2\** are $`\left( b,s,h/2 \right)`$.

**Second linear layer (TP region)**

1.  *B1* and *B2* are row-linear layers, so they restore the hidden
    dimension.

2.  *W1* and *W2* are $`\left( b,s,h \right)`$ that need to be summed
    together.

**Final transition (TP → SP)**

- *g\** operation (reduce-scatter) reduces for previous row-linear
  correctness while scattering along the sequence dimension.

- *W1\** and *W2\** are $`\left( b,s/2,h \right)`$.

**Expert Parallelism (EP)** makes use of the nature of MoE architecture
which splits the big FFN network into several smaller expert networks
and route every token to a specific expert network. So, we can easily
implement parallelism across the expert’s dimension and distribute each
expert feedforward layer on a different GPU. We just need to route the
hidden states of a token to the right expert relying on the
**all-to-all** communication. Below diagram from blog [<u>Mixture of
Experts Explained</u>](https://huggingface.co/blog/moe) demonstrated MoE
very well.

<div align="center">
  <img src="https://raw.githubusercontent.com/uMartinXu/intel-technology-enabling-for-openshift/main/docs/images/Expert_Parallelism.png" 
       width="800" 
       alt="Expert Parallelism" />
  <p><b>Expert Parallelism</b></p>
</div>

**Context Parallelism (CP)** splits the LLM data stream along the
sequence dimension to support the long context (e.g., llama 4 Maverick
scaling to 1M tokens per sequence) which might exceed the memory
available on a single GPU even using TP, since processing the full long
sequence consumes much more memory in the attention step. The so-called
**Ring Attention** technology can be used to implement the CP. In the
attention stage, each GPU only generates its own KV cache and then using
the Ring Algorithm to all-gather the KV Cache among all the other GPUs.

<div align="center">
  <img src="https://raw.githubusercontent.com/uMartinXu/intel-technology-enabling-for-openshift/main/docs/images/Ring_Attention.png" 
       width="800" 
       alt="Ring Attention" />
  <p><b>Ring Attention</b></p>
</div>

It actually implements a standard ring based all-gather Communication
primitive. Compared with the traditional pairwise algorithm, it can
overlap the KV cache communication with the attention computing.

When we talk about the Ring based Collective Communciation we will talk
more about it.

<div align="center">
  <img src="https://raw.githubusercontent.com/uMartinXu/intel-technology-enabling-for-openshift/main/docs/images/Communication_overlap_with_computation.png" 
       width="800" 
       alt="Communication overlap with computation" />
  <p><b>Communication overlap with computation</b></p>
</div>

**Pipeline Parallelism (PP)** splits the LLM along the Model layers. For
example, if we have 8 GPUs to handle GPT-3 17B model, we could put
layers 1-12 on GPU 1, layers 13-24 on GPU 2, and so on. Each GPU only
needs to store and process a portion of the model's layers,
significantly reducing the memory requirements per GPU. Each GPU only
needs **Point-to-Point(P2P) communication** to the GPU handle the next
layers.

The challenge of the PP is to reduce the bibles in the PP. Splitting the
LLM data stream along the batch dimension into the micro-batches and
using the proper pipeline schemes can reduce the bibles. We will not
dive into these pipeline schemes. Below diagram is the classic pipeline
scheme.

<div align="center">
  <img src="https://raw.githubusercontent.com/uMartinXu/intel-technology-enabling-for-openshift/main/docs/images/Pipeline_Parallelism.png" 
       width="800" 
       alt="Pipeline Parallelism" />
  <p><b>Pipeline Parallelism</b></p>
</div>

**5D Parallelism and Collective Communication**

The diagram below from the [**<u>Ultra-Scale
Playbook</u>**](https://nanotron-ultrascale-playbook.static.hf.space/index.html?section=high-level_overview#high-level_overview)
effectively illustrates the five parallelism algorithms utilized in
modern LLM workloads and their corresponding Collective Communication
primitives. As indicated by the legend, diamond markers represent
operations communicating activations, while circular markers represent
operations moving parameters.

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
       width="1000" 
       alt="5D Parallelism and Collective Communication" />
  <p><b>5D Parallelism and Collective Communication</b></p>
</div>

**Inference Considerations and Parallelism  **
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

## CCL libraries

To Be Added

## Summary

By examining LLM architecture, parallel computing, and collective
communication operations, we gain a comprehensive understanding of the
core requirements for designing a competitive AI compute and networking
platforms. This analysis highlights the critical challenges in memory
utilization, computational efficiency, and communication overhead that
must be addressed to deliver a high-performance, low-latency AI network.
such a solution depends on the seamless integration and enablement of
the entire hardware and software stack. For further technical details
about the AI network hardware and software please explore other articles
in the [Intel Enterprise AI Foundation for
OpenShift](https://github.com/intel/intel-technology-enabling-for-openshift/wiki/RoCE-Networking%E2%80%90Based-LLM-Post%E2%80%90Training-Solution-with-Intel-Enterprise-AI-Foundation-for-OpenShift).

## Reference
