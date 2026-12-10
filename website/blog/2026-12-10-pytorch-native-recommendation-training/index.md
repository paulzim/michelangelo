---
slug: pytorch-native-recommendation-training   # proposed; never change after publishing
title: "PyTorch-Native Feature Transformation and Training Framework for Uber Eats Recommendation"
title_meta: "PyTorch-Native Recommendation Training at Uber Eats"   # proposed
description: "How Michelangelo AI trains Uber Eats recommendation models on PyTorch: Ray Data pipelines, resumable and reproducible training, and model and system co-design."   # proposed
authors: [ke-chen, xandra-zhu, peng-zhang, peng-chen]   # keys must exist in website/blog/authors.yml first
image: ./pytorch-native-recommendation-training.jpg   # featured image; crop ~1.91:1 so it doubles as the social card
keywords: [michelangelo ai, pytorch recommendation model training, generative recommender, tensorflow to pytorch migration, ray data, ray train, pytorch lightning, fsdp, flashattention]   # proposed
tags: [pytorch, ray, distributed-training, feature-engineering, recommendation-systems]   # proposed
---

![Abstract illustration of glowing orange light streams rising through a stack of translucent layers, above a grid of circuit-like tiles and nodes on a dark blue background](./pytorch-native-recommendation-training.jpg)

## Introduction

Michelangelo, Uber's AI platform, trains the deep learning models behind products across Mobility and Delivery. Instead of every team building and maintaining its own training stack, Michelangelo provides a shared framework that covers the whole path from features to a servable model: scheduling jobs across GPU providers and hardware types, loading features from storage in multiple regions, preprocessing data, running distributed training, and packaging trained models for serving.

<!-- truncate -->

A shared framework is only useful if it keeps up with the models people want to train. Each jump in model size, from tens of millions of parameters to billions, has changed what Michelangelo needs to provide. The most recent jump came from Uber Eats.

As described in [Next-Gen Restaurant Recommendation with Generative Modeling and Real-Time Features](https://www.uber.com/us/en/blog/next-gen-restaurant-recommendation/), the Uber Eats home feed has moved to a transformer-based Generative Recommender (GenRec). The motivation is scaling: traditional recommendation models tend to plateau as they grow, while generative transformers follow scaling laws ([Kaplan et al., 2020](https://arxiv.org/abs/2001.08361); [Zhai et al., 2024](https://arxiv.org/abs/2402.17152)), so their quality improves predictably with more parameters, data, and compute. Making that move meant migrating Uber Eats modeling from TensorFlow to PyTorch and training much larger, more expensive models. For Michelangelo, the challenge was to support that scale-up without a matching increase in infrastructure cost, and to do it in ways that benefit every PyTorch workload on the platform, not just one model.

At PyTorch Conference 2026, we presented how Michelangelo met that challenge. This blog summarizes the talk. We describe how we:

- Built a PyTorch-native data pipeline: feature preprocessing as PyTorch layers on Ray Data, which cut feature processing time from 23 hours to 1.5 hours, and a Ray Data loader that made training 8–66% faster than our previous loader.  
- Made distributed training on Michelangelo resumable and reproducible.  
- Co-designed the model and the training framework with the Uber Eats team during the TensorFlow-to-PyTorch migration, which increased training throughput by 65× without increasing infrastructure cost.

---

## Background

### What GenRec Asks of the Training Framework

For a training framework, GenRec differs from earlier recommendation models in a few concrete ways. It learns from sequences of user actions on the platform,¹ and those sequences vary widely in length. It scores many candidate stores in a single pass, so each training example carries more data and more computation. And because quality keeps improving with scale, the model, its embedding tables, and its training data all keep growing.

Each of these traits puts pressure on a different part of Michelangelo:

- **Data:** more rows and features per run, so preprocessing and data loading must keep GPUs busy without growing CPU cost.  
- **Compute:** long, variable-length sequences make attention, embedding lookups, and padding the dominant costs.  
- **Memory and communication:** models that outgrow a single GPU's memory need sharding and fast interconnects.  
- **Reliability:** longer, larger jobs must survive failures, and experiments must be reproducible so that small metric gains can be trusted.

The rest of this blog follows these pressures through the training pipeline.

### Why We Moved to PyTorch

We migrated Uber Eats recommendation modeling from TensorFlow to PyTorch mainly because PyTorch has better support for Generative Recommender architectures. It also gives us native distributed training and LLM tooling, such as FSDP, DeepSpeed, and FlashAttention, and flexible inference options, including TorchScript, ONNX, and TensorRT. Most of the efficiency work in this blog builds on that ecosystem.

A training iteration has four parts: data transformation, data loading, model computation, and distributed communication. Speeding up one part often just moves the bottleneck to another. Faster GPU kernels don't help if the GPU is waiting for input, and a more scalable data reader doesn't help if CPU batch preparation still blocks each training step.

So instead of optimizing one stage at a time, we worked on all four, as summarized in Figure 1\. The rest of this blog follows the same order: first the data pipeline, then training reliability, and finally model and system co-design.

![Three-column diagram of training efficiency improvements. Data transform and loading: PyTorch-native data transformation, Petastorm to Ray data loader, dynamic sequential features. Computation: model parallelism, mixed-precision training, Flash Attention, multi-hash embeddings, high-end GPUs such as B200, torch.compile kernel fusion, large batch training, activation checkpointing. Communication: data parallelism, high-speed interconnects, B200 RDMA, hybrid parallelism.](./training-efficiency-overview.png)

*Figure 1: Training efficiency improvements across data transformation and loading, computation, and communication.*

---

## A PyTorch-Native Data Pipeline

We describe the data pipeline in detail in our companion post, [Modernizing Michelangelo with Ray Data: Native Transform and the Ray Data Loader](/blog/ray-data-native-transform-data-loader). Here we summarize what it means for model training.

### Feature Transformation as PyTorch Layers

Michelangelo originally preprocessed features with Spark transformers written in Scala and Java. Adding a transformation meant a JAR release, errors were hard to trace, online (Java) and offline (Python) implementations could drift, and the full model couldn't be served on GPU because preprocessing lived outside the model graph.

We replaced them with Native Transform, which expresses preprocessing as native PyTorch layers. Stateful layers, such as normalization, bucketization, and vocabulary indexing, are fitted with statistics computed from the dataset. Stateless layers, such as clip, log, concat, and pad, are pure tensor operations. Because the result is an ordinary PyTorch module, the assembler can fuse it with the trained model into one servable graph. Training and serving then run exactly the same transform logic and weights, and the whole model can run on GPU.

Native Transform runs on Ray Data. It sorts the layers topologically and, for each level, fits statistics with Ray Data's `aggregate` and transforms data with `map_batches`.

### Data Loading with Ray Data

For years, Michelangelo's PyTorch pipelines loaded data with Petastorm, which reads, shuffles, and batches data inside each training worker. We migrated them to Ray Data, which reads data in separate tasks and writes blocks into a shared object store. Read parallelism is no longer tied to the number of GPUs, and Ray Data gives us better observability and controls such as block size, concurrency, and prefetching.

Switching frameworks alone wasn't enough: with default settings, some pipelines trained more slowly. The fix was to move CPU batch preparation off the critical path. A producer thread now prepares and prefetches the next batches while the GPU trains on the current one. With that change, per-workload tuning, and shadow validation of model quality and training time before each migration, training was 8–66% faster than with Petastorm across the pipelines we measured.

---

## Reliable Training at Scale

Faster training only helps if long jobs finish and their results can be trusted. We added two capabilities to the trainer for this: checkpoint-and-resume, and end-to-end reproducibility.

### Checkpoint and Resume

Large training jobs can run for many hours, and transient failures and preemptions are inevitable at that scale. Instead of restarting from scratch, a failed job now finds the latest recovery checkpoint and resumes from there. We support three checkpointing modes, shown in Figure 2:

- **Per-epoch** checkpoints after every epoch, with automatic retry within the run. This suits multi-epoch training jobs.  
- **Async** overlaps checkpoint I/O with training. The trainer clones the state to CPU memory and writes it in the background with an atomic save, so the next epoch starts immediately.  
- **Mid-epoch** checkpoints at chunk boundaries within each epoch. Training files are split into deterministic chunks, so a resumed job continues at the next unfinished chunk. This gives fault tolerance for long epochs with large models and datasets.

![Diagram of three checkpointing modes. Per-epoch: checkpoint after every epoch with automatic retry. Async: overlaps checkpoint I/O with training using a CPU clone and background write. Mid-epoch: checkpoint at chunk boundaries and resume at the next unfinished chunk. Below, a flow from failure or preemption, to finding the latest recovery checkpoint, to resuming training.](./checkpointing-modes.png)

*Figure 2: Per-epoch, async, and mid-epoch checkpointing.*

### End-to-End Reproducibility

To compare two experiments, we need to know that a metric difference comes from the change being tested, not from run-to-run noise. Our goal was that two pipelines trained on the same dataset produce the same evaluation metrics.

Randomness enters training in two places, and we addressed both:

- **On the model side,** we seed everything in PyTorch Lightning and seed every Ray Train worker. Weight initialization, dropout, and other random operations are then identical across runs.  
- **On the data side,** the model must also see data in the same order. We seed the Ray Data loader end to end: input file ordering and shuffling, block order (with `preserve_order` enabled), and batch shuffling. We also update the seed each epoch, so every epoch sees a different order that's still the same across runs.

With both in place, two independently trained models match on offline evaluation metrics to within 1e-5, and their training loss matches at every step, as shown in Figure 3\. The same determinism makes mid-epoch resume reliable, because a resumed job replays exactly the data it would have seen.

![Line chart of training loss by step. Loss drops quickly from about 3 to under 2, then stays near 1.6 past step 4,000. The curve is pink up to about step 2,000, labeled the second training run, and purple after that, labeled the first training run.](./reproducible-training-loss.png)

*Figure 3: Two independent distributed training runs (red and purple) have consistent training loss at every step.*

---

## Model and Training System Co-Design

During the TensorFlow-to-PyTorch migration, we optimized the GenRec model and the training system together. Combined, these optimizations increased training throughput significantly by 65× without increasing infrastructure cost. The table lists each optimization and the throughput gain we measured for it.

| Optimization | What it does | Throughput gain |
| :---- | :---- | :---- |
| Dynamic sequence padding | Pads each batch to its longest sequence instead of a global maximum | 1.4× |
| Multi-hash embeddings | Replaces direct embedding indexing with hashed lookups into a shared table | 2.8× |
| FlashAttention v2 | Keeps attention in fast on-chip memory and fuses it into one kernel | 1.4× |
| NVIDIA B200 with RDMA | Uses NVLink within a node and GPUDirect RDMA across nodes | \~4× (vs. H100 without RDMA) |
| `torch.compile` | Fuses kernels and reduces CPU kernel-launch overhead | up to \~3× |
| Mixed precision | Uses BF16 for fast operations and FP32 for precision-sensitive ones | 1.6× |

### Dynamic Sequence Padding

GenRec consumes user action sequences, which vary widely in length. Padding every sequence to a global maximum wastes memory and spends attention computation on padding tokens, and it slows inference traffic in particular. Instead, we pad each batch to its longest sequence, as shown in Figure 4, using masking that is safe for TorchScript. We apply the same padding in training and in TensorRT serving. This saves memory when sequence lengths are highly skewed, avoids wasted attention computation, and makes data loading more efficient.

![Three sequences of 6, 2, and 4 items padded with TorchScript-safe masking. Global fixed-length padding adds grey padding cells out to the maximum length; in-batch padding, outlined in green, pads only to the longest sequence in the batch.](./dynamic-sequence-padding.png)

*Figure 4: Global fixed-length padding (gray) compared with in-batch padding to the longest sequence (green).*

### Faster Embeddings and Attention

Profiling in Figure 5 showed that direct embedding indexing for sequence tokens took more than half of CUDA kernel time. We replaced it with multi-hash embeddings shown in Figure 6, which map each token index through five hash functions into a shared table. This reduced embedding lookup and assembly time with comparable model quality.  
![Pie chart of CUDA kernel time by kernel. One slice, an indexing backward kernel, takes 58.6 percent; many small slices make up the rest.](./embedding-profile-cuda-kernel-time.png)  
*Figure 5: Direct indexing was over 50% Cuda kernel time*   
![Diagram of multi-hash embedding. An index, idx, goes through five hash functions, h1 to h5. Each selects a row in a shared embedding table, and the five rows are summed to produce the multi-hash embedding.](./multi-hash-embedding.png)  
 *Figure 6: Multi-hash Embedding of token idx using 5 hash functions for parameter sharing*   
 

For the sequential transformer, we adopted FlashAttention v2. It splits attention into tiles that fit in on-chip SRAM, which is about 10× faster than HBM, and fuses the query-key product, softmax, dropout, and weighted sum into a single CUDA kernel.

### Hardware, Compilation, and Precision

**B200 with RDMA.** NVIDIA Blackwell B200 GPUs give us dual-die compute and 192 GB of HBM3e for larger local batches. Within a node, GPUs communicate over fifth-generation NVLink at 1.8 TB/s per GPU. Across nodes, GPUDirect RDMA moves data between GPUs while bypassing the host CPU and memory.

**`torch.compile`.** Compiling the model applies kernel fusion, operator scheduling, and CUDA graphs, which reduces memory operations and CPU kernel-launch overhead. We train with the compiled model and keep an eager version for TorchScript and TensorRT export.

**Mixed precision.** Forward and backward passes use automatic mixed precision: BF16 for linear layers, matrix multiplications, and activations, and FP32 for precision-sensitive operations such as softmax and LayerNorm. Master weights and optimizer states stay in FP32, and the model is cast to BF16 for serving. We illustrate the automatic mixed-precision training (AMP) in Figure 7\.  
![Flow diagram of automatic mixed-precision training in six numbered steps: FP32 data input, AMP forward pass, AMP backward pass, AMP gradients, FP32 master weights, and BF16 model weights that feed the next forward pass. The FP32 master weights are also cast to BF16 model weights for inference.](./automatic-mixed-precision-training.png)
Figure 7: Adapting AMP during Training

### Scaling Beyond One GPU's Memory

As models grow, GPU memory becomes the main constraint. Weights, gradients, and optimizer states all take up memory, and activations can take up even more. We use two complementary techniques:

- **Activation checkpointing** discards selected intermediate activations during the forward pass and recomputes them during the backward pass. It reduced peak GPU memory by up to 40% at about 5% extra compute, with no effect on convergence. We showcase an example of selective activation checkpointing in Figure 8\.  
![Two diagrams. In a standard forward and backward pass, layers 1 to 4 each keep their activations in memory while gradients are computed backward. With activation checkpointing, only activations 1 and 3 stay in memory, and layers 2 and 4 are recomputed during the backward pass.](./activation-checkpointing-example.png)
Figure 8: Activation Checkpointing Example

- **Hybrid sharding with FSDP2 or DeepSpeed** shards parameters, gradients, and optimizer states within a node, using all-gather and reduce-scatter over NVLink. Across nodes, it replicates the sharded model and all-reduces gradients over RDMA. This keeps the heaviest communication on the fastest interconnect. We illustrate this process in Figure 9\.

![Hybrid sharding across two hosts with eight GPUs each. Within each host, parameters, gradients, and optimizer states are sharded across the GPUs, connected over NVLink. The second host holds a replica of the same layout, linked to the first for inter-node replication. A note under the diagram says P, G, and O stand for parameters, gradients, and optimizer states.](./hybrid-sharding.png)

*Figure 9: Hybrid sharding. Parameters (P), gradients (G), and optimizer states (O) are sharded within a node and replicated across nodes.*

The two techniques can be combined, but they need care: watch model quality and check workflow compatibility when you enable them together. No single configuration is best for every model.

---

## Key Takeaways

- **Tune based on the actual workload and profiling.** Data loading, network, Ray Train, checkpointing, and logging settings all depend on the workload. Ray Data configuration (e.g. block size, concurrency) also plays an important role in the performance.  
- **Explore parallelism strategies together with batch size.** Try combinations of DDP, activation checkpointing, and FSDP or DeepSpeed to find a stable production configuration. A larger batch size doesn't always mean higher throughput.  
- **High GPU utilization doesn't always mean a healthy system.** On data-bound workloads in particular, utilization can look high while the GPU does little useful work.  
- **Monitor the whole system, not just job throughput.** Track data loading time, scheduling time, failure recovery, goodput, and model FLOPs utilization (MFU), in addition to the throughput of individual jobs.

---

## Conclusion

Training larger recommendation models efficiently takes work across the whole pipeline. By expressing feature preprocessing as PyTorch layers on Ray Data, loading data with Ray Data, making the trainer resumable and reproducible, and co-designing the model with the training system, we can train much larger Uber Eats GenRec models without increasing infrastructure cost. 

Next, we plan to scale to larger models and longer sequences. That work includes hybrid parallelism, lower-precision training such as FP8, attention kernels for variable-length inputs, and broader production use of Native Transform on Ray Data.

Michelangelo is open source. You can find [Native Transform](https://github.com/michelangelo-ai/michelangelo/tree/main/python/michelangelo/lib/native_transform) and the [PyTorch Lightning trainer](https://github.com/michelangelo-ai/michelangelo/tree/main/python/michelangelo/lib/trainer/torch/pytorch_lightning) built on Ray Train at [michelangelo-ai.org](https://michelangelo-ai.org/). The full talk is available in the \[PyTorch Conference 2026 recording\](PLACEHOLDER: video link).

---

## Acknowledgements

This work was a team effort. We'd like to thank Yicheng Chen, Peng Ye, Kyle Koon, Arushi Arora, Evelyn Liu, Nolan Foster, Frank Chen, Bekzat Abdulla, Jiapei Huang, Bo Ling, Di Yu, Haoyao Chen, Yun Zhang, Anatoli Papirovski, Ashwinkumar Badanidiyuru Varadaraja, Himaanshu Gupta, Chris Harris, Sally Mihyoung Lee, Zhitao Li, Eric Chen, Viv Keswani, and many other Uber team members.

---

*¹ Behavioral features are processed under Uber's Privacy Policy and data retention standards. No individually identifying data is used outside Uber's approved purposes.*

*Apache®, Apache Spark™, Apache Arrow™, and their logos are registered trademarks or trademarks of the Apache Software Foundation in the United States and/or other countries. No endorsement by the Apache Software Foundation is implied by the use of these marks.*

*NVIDIA®, Blackwell, NVLink, and TensorRT are trademarks and/or registered trademarks of NVIDIA Corporation in the U.S. and other countries.*

*PyTorch, the PyTorch logo, and any related marks are trademarks of The Linux Foundation.*

*Ray® is a trademark of Anyscale, Inc.*

---

## Notes for Paul and co-authors (remove before publishing)

- **Relationship to the companion post:** this post summarizes Native Transform and the Ray Data loader in about 600 words and links to the Ray Data post for details. If the two posts publish on different dates, update both companion links.  
- **65× claim:** this is the headline on slide 22\. The six per-optimization gains were measured separately. The first five multiply to about 66×, which leaves out mixed precision. Confirm with Xandra and Peng how 65× was derived, or show only the per-optimization gains.  
- **15× vs. 19×:** 15× (23 h to 1.5 h) is Ray Data tuning against Ray's default configuration. 19× less CPU time is the comparison with Spark, normalized per week of data processed. The post states both without mixing the baselines.  
- **Reproducibility:** "within 1e-5" is based on a measured maximum difference of 8.4e-6 across offline metrics. The slide says "\<\< 1e-05".  
- **GenRec background:** the pointwise-to-listwise description comes from the earlier "Towards Billion-Parameter Models" deck and the public next-gen recommendation blog. That deck's model size, serving latency, and business metrics are left out on purpose. Add them only if approved for external use.  
- **Privacy footnote:** taken from slide 22\. Confirm the wording with legal or privacy reviewers.  
- **Model sizes in the intro:** the deck says "1 B – 30 B+" for 2025 onward. The post says "billions of parameters". Confirm if you want a specific number.  
- **Open-source scope:** confirm that Native Transform and the Lightning trainer are both public at michelangelo-ai.org, and link the exact repository paths.  
- **Figures:** export from the PyTorch Conference deck after publication approval. Each placeholder gives the slide number.  
- **Byline:** confirm the author order, and whether Paul is credited.
