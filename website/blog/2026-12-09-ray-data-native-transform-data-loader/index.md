---
slug: ray-data-native-transform-data-loader   # proposed; never change after publishing
title: "Modernizing Michelangelo with Ray Data: Native Transform and Ray Data Loader"
title_meta: "Migrating from Spark and Petastorm to Ray Data"   # proposed
description: "Ray Data for feature preprocessing and PyTorch data loading: how Michelangelo AI moved from Spark and Petastorm to Native Transform and a Ray Data loader."   # proposed
authors: [ke-chen, arushi-arora]   # keys must exist in website/blog/authors.yml first
image: ./ray-data-native-transform-data-loader.jpg   # featured image, already 1.91:1, so it doubles as the social card
keywords: [michelangelo ai, ray data, petastorm, native transform, feature preprocessing, pytorch data loader, distributed training]
tags: [ray, ray-data, pytorch, feature-engineering, distributed-training]
---

![Abstract illustration of glowing blue, gold, and purple streams of light flowing out of a circuit-like block structure, narrowing through a central channel, and fanning out into glowing rings on a dark blue background](./ray-data-native-transform-data-loader.jpg)

## Introduction

Machine learning powers a wide range of products at Uber. On the Mobility side, models support dynamic pricing, fraud detection, and ETA estimation. On the Delivery side, they rank the Uber Eats home feed, power semantic search, order items on store pages, and help customer support. Michelangelo, Uber's AI platform, provides the training infrastructure behind all of these use cases.

<!-- truncate -->

Over the past several years, the models we train have grown from tens of millions of parameters to billions, roughly a 1,000× increase. Our training stack has changed with them: from Spark ML, TensorFlow, and Horovod to PyTorch and PyTorch Lightning on Ray, and more recently to DeepSpeed and FSDP on NVIDIA® H100 and B200 GPUs.

Larger models and faster GPUs put more pressure on everything that happens before the GPU. A B200 can only train as fast as features are prepared and batches are delivered to it. In Michelangelo, two steps sit directly in that path, and both still ran on older stacks: feature preprocessing ran on Apache Spark™, and training data loading ran on Petastorm.

Michelangelo's distributed training infrastructure already runs on Ray on Kubernetes®, as described in [Uber's Journey to Ray on Kubernetes](https://www.uber.com/eg/en/blog/ubers-journey-to-ray-on-kubernetes-ray-setup/), and our LLM training stack already uses Ray Train, as described in [Open Source and In-House: How Uber Optimizes LLM Training](https://www.uber.com/us/en/blog/open-source-and-in-house-how-uber-optimizes-llm-training/). This blog describes how we moved the two remaining data-heavy steps i.e. feature preprocessing and training data loading onto Ray Data, building on the work we presented at [Ray Summit 2026](https://www.youtube.com/watch?v=lhOq0h7KPK8).

- **Feature preprocessing: from Spark to Ray Data.** Native Transform expresses preprocessing as PyTorch layers on Ray Data. After tuning, transform time for a production dataset fell from 23 hours to 1.5, using about 19× less CPU time and 3× less memory than Spark.  
- **Training data loading: from Petastorm to Ray Data.** We moved PyTorch and Lightning pipelines to a Ray Data–based loader. After targeted optimization, training was 8% to 66% faster than with Petastorm across the pipelines we benchmarked.

---

## Background: Michelangelo's Training Workflow

A typical Michelangelo training pipeline runs as a sequence of steps, as shown in Figure 1:

- **Feature preparation** joins feature tables and produces training, validation, and test data.  
- **Transform** preprocesses raw features into model-ready inputs, such as normalized values, buckets, and vocabulary indices.  
- **Trainer** trains the model on the transformed data.  
- **Assembler** packages the feature transformers and the trained model into one servable model.  
- **Evaluator** produces offline evaluation reports.  
- **Pusher** publishes the servable model for online serving.

![Training workflow diagram: feature_prep passes data to transform and then to the trainer; the assembler combines the feature transformers and the trained model into a servable model for the evaluator and pusher. Ray and PyTorch logos point to the transform, trainer, and evaluator steps.](./michelangelo-core-training-workflow.png)
*Figure 1: Michelangelo's core training workflow. The transform step and the trainer's data loading now run on Ray.*

This blog focuses on two of these steps: the transform step, and the data loading inside the trainer. Both are data-heavy: the transform step determines how soon training can start, while data loading determines how fast batches reach the GPU.

---

## Part 1: Native Transform, from Spark to Ray Data

### Problems with Spark-Based Transformers

Michelangelo originally ran feature preprocessing with Spark transformers. As our models and datasets grew, this design caused several recurring problems:

- **Adding a transformer was slow.** A new transformation meant writing Scala or Java, building a JAR, releasing it to an artifact repository, and updating Python bindings in the model repository.  
- **Debugging was hard.** Errors surfaced from inside the compiled JAR, far from the transform configuration that caused them.  
- **Serving had extra latency.** Online, transforms ran as sequential, non-batched stages. Offline, data was converted several times between Spark DataFrames and model tensors.  
- **Online and offline logic could drift.** Online serving used a Java implementation and offline used Python, so the same feature could be computed in two slightly different ways.  
- **The full model couldn't run on GPU,** because preprocessing lived outside the model graph.

### Preprocessing as PyTorch Layers

To solve these problems, we built Native Transform, which expresses feature preprocessing as native PyTorch layers. Because the transforms are ordinary `torch.nn.Module` objects, they process data at tensor throughput, combine with the main model into one graph, and can be served on GPU both online and offline. Online and offline behavior stays the same, because both run exactly the same layers with the same fitted parameters.

Native Transform provides two kinds of layers:

- **Stateful layers** need statistics from the dataset before they can run. Examples include normalization, min-max scaling, bucketization, and ID or vocabulary indexing.  
- **Stateless layers** are pure tensor operations, such as clip, floor, ceil, scale, divide, log, concat, stack, tile, pad or crop, and fill-missing.

Users describe preprocessing in a declarative YAML spec. Each entry names a layer and its input and output columns, and a layer can consume the output of an earlier one. Native Transform compiles the spec into a single TorchScript-compatible module that runs the layers as a directed acyclic graph.

### Why Ray Data

Native Transform needs a distributed engine to compute statistics and transform billions of rows. We chose Ray Data, a Python-native, Arrow-based framework for distributed streaming batch processing. Ray Data splits a dataset into blocks across a Ray cluster and processes them in parallel.   
Compared with Spark, Ray Data gave us several practical advantages:

| Property | What it means for feature preprocessing |
| :---- | :---- |
| Python-native | Transform logic is written in PyTorch, like model training. There's no JVM boundary and no Py4J serialization on every batch. |
| Zero-copy Arrow format | Arrow buffers share memory with NumPy and PyTorch for compatible numeric tensors, with no intermediate Pandas round trip. |
| Pipeline fusion | Multiple transform layers fuse into one Ray task, and read, transform, and write stream end to end without materializing intermediate results. |
| Memory efficiency | Workers are Python processes with no JVM heap or garbage-collection pauses. A shared object store keeps one copy per node, and streaming backpressure reduces spilling and out-of-memory errors. |
| Same code for training and serving | Offline inference runs the PyTorch module directly, so offline and online serving use identical transform logic and weights. |
| Dynamic scheduling | Tasks are placed dynamically across Kubernetes workers, with no fixed executor allocation or shuffle-service bottleneck. |

### Fit, Build, Transform

Stateful layers create a dependency problem: a layer can't be fitted until its inputs exist, and those inputs may be the outputs of other layers. Native Transform solves this by sorting the layers topologically and processing them one level at a time. Each level goes through three stages, as shown in Figure 3:

1. **Fit:** Ray Data's `aggregate` computes the statistics the level's stateful layers need.  
2. **Build:** The level's layers, now carrying their fitted parameters, are compiled into a PyTorch module.  
3. **Transform:** `map_batches` runs that module over the data and produces the inputs for the next level.

After the last level, Native Transform builds the full module and runs a final transform over the whole dataset. The output is written to Parquet and used as training input. Later, the assembler fuses the same transform module with the trained model into one servable graph.

![Diagram of the Native Transform flow: a transform spec (declarative YAML, topological sort) feeds a repeating fit, build, and transform loop using Ray aggregate stats, Torch layers compiled to a module, and Ray map_batches. Transformed data is saved to Parquet for PyTorch training, and the assembler fuses the transform with the main model into a single servable graph.](./native-transform-fit-build-transform.png)

*Figure 2: Fit, build, and transform repeat once per topological level. The resulting module is fused with the trained model for serving.*

A few implementation details matter at scale. In the fit stage, we project only the columns being aggregated, skip statistics that earlier levels already computed, and submit aggregations in chunks so that a spec with hundreds of columns doesn't produce one huge aggregation call. In the transform stage, we wrap the module in a predictor and pass it to `map_batches`.  
Our transform layers are lightweight, so they run on CPU with one CPU per task. `columns_to_keep` drops inputs that no later level needs.

### Running at Production Scale

We evaluated Native Transform on the Uber Eats home feed Generative Recommender (GenRec) model. In production, a Spark job joins feature tables, Native Transform on Ray Data does most of the preprocessing, and a Ray trainer trains the model on H100 or B200 GPUs. A typical run processes 4 weeks of data: more than 700 million rows, about 20 TB of Parquet, about 320 feature columns, and more than 380 transform layers. It runs on 100 worker pods with 8 CPUs and 256 GB of memory each.

Running at this scale exposed failures that small tests never showed. The most instructive ones were:

- **Head node out of memory.** Head memory grew without bound on an older Ray version, and transform tasks were scheduled on the head by default. We upgraded Ray and made the head node unschedulable for tasks.  
- **Read and write failures.** With 10–100 TB of data and 128 MB blocks, the large file count overloaded connections to our distributed file system. We reduced upstream and output file counts and retried transient I/O errors.  
- **Arrow schema mismatches.** Label columns were stored as `int32` in some Parquet partitions and `double` in others. We now cast labels to a fixed float type at write time.  
- **Object spilling.** Spilled objects filled a pod's local volume and killed the pod. We increased object store memory and spill volume size, and capped reads per worker.

### Performance Optimization

With Ray Data's default configuration, transforming the 4-week dataset took about 23 hours. Four changes, applied in sequence, brought it down to about 1.5 hours, a cumulative 15× improvement:

| Optimization | What changed | Gain | Runtime |
| :---- | :---- | :---- | :---- |
| Baseline | Default configuration | — | 23 h |
| Scheduling loop | Batched block metadata fetches and updated resource usage incrementally | 4.2× | 5.5 h |
| Fewer output files | Raised the minimum rows per output file to reduce file-system metadata overhead | 1.4× | 4 h |
| Larger read blocks | Increased block size from 128 MB to 512 MB to reduce scheduling overhead | 2.1× | 1.9 h |
| PyArrow batch format | Used PyArrow batches and fused transform and conversion tasks | 1.2× | 1.5 h |

The largest gain came from Ray Data's streaming scheduler. Profiling showed two sources of overhead in each round of the scheduling loop. First, block metadata was fetched one block at a time, with a blocking `ray.get` call per block. We changed the loop to fetch metadata for all pending blocks in one call per round. Second, every task dispatch recomputed resource usage across the whole operator topology. We changed it to recompute only the dispatched operator and its upstream operators. Together, these changes cut the time of a scheduling round from 5.59 seconds to 2.96 seconds.

### Full-Scale Run and Comparison with Spark

With these fixes in place, we ran the full production workload for the GenRec model: 26 weeks of data, 4.5 billion rows, and 102 TB of input Parquet across 742 columns. It finished in about 11 hours on 100 workers, with stable CPU and memory utilization throughout. The output is a 151 KB PyTorch transform module that is packaged with the model for online serving. Preprocessing logic that used to be spread across Scala JARs, Python bindings, and a separate Java serving path now fits in one small PyTorch module.

We also compared the run with the previous Spark transform. Spark processed 18 weeks of data in 12 hours using 9,600 CPUs and 77 TB of memory. Ray Data processed 26 weeks of data in 11 hours using 800 CPUs and 26 TB of memory. Normalized for the amount of data processed, that's about 19× less CPU time, with 3× less memory.

---

## Part 2: The Ray Data Loader, from Petastorm to Ray Data

Native Transform made preprocessing fast and consistent with serving. The next challenge is delivering the transformed data to the GPUs fast enough to keep them busy.

For years, Michelangelo's PyTorch pipelines used Petastorm, an open-source Parquet data loader originally developed at Uber. Training already ran on Ray, but data loading didn't. Petastorm sees limited upstream development, while Ray Data is actively evolving, integrates natively with Ray Train, and fits our move to standardize on Ray from Native Transform through training to GPU scoring. Closing that gap meant migrating more than 1,000 PyTorch and Lightning pipelines across 150-plus projects, with jobs that average about 3 hours and reach about 30 hours at P99.

### Why Ray Data for Data Loading

With Petastorm, each training worker reads its own shard, shuffles it, prepares batches, and feeds its GPU. Ray Data separates the reads: Ray tasks pull Parquet into Arrow blocks in the object store, and training workers consume those blocks.

![Petastorm data loading: Parquet files on HDFS are shuffled and sharded, then each training process on the GPU host reads data with its own reader thread, shuffles rows, buffers them, prepares batches, and feeds its GPU, ending in a DDP all-reduce.](./petastorm-data-loading.png)
![Ray Data loading: Ray read tasks pull Parquet files from HDFS and shuffle files and blocks, writing Arrow blocks to a shared-memory object store. Each training process prefetches blocks, prepares batches, and feeds its GPU, ending in a DDP all-reduce.](./ray-data-loading.png) 
*Figure 3: Petastorm loads data inside each training worker. Ray Data reads with separate tasks that write to a shared object store.*

In addition to the evolution of platform, Ray Data offered three practical advantages:

- **Independent CPU scaling.** Read tasks aren't bound to training workers, which opens the door to scaling CPU resources independently using heterogeneous clusters: CPU-only nodes for loading, GPU nodes for training.  
- **Debuggability and observability.** Ray-native metrics and dataset stats show where time goes in the data path, so bottlenecks are easier to find.  
- **Workload-specific tuning.** Block size, concurrency, and prefetching can be tuned per workload.

### How We Migrated Without Breaking Models

Swapping a data loader changes how data is read, shuffled, and delivered, so it can change both how fast a job trains and how well the model converges. We started with high-GPU-hour pipelines and ran Petastorm and Ray Data side by side with the same model, dataset, hardware, and config. Three metrics mattered most:

- **Model quality.** Ray Data reads and shuffles differently from Petastorm, which can change convergence. Validation loss and key metrics had to stay within an acceptable range of Petastorm's.  
- **Training time.** GPUs are the most expensive resource in our training stack, so a migration couldn't make jobs slower. We allowed no wall-clock regression.  
- **GPU utilization.** We tracked it as an efficiency indicator but didn't block a migration on it alone. For data-bound jobs, utilization can fall even as training gets faster.

Every failure or regression either exposed a Ray Data issue we could fix or pointed to a bottleneck, so we closed those gaps before a wider rollout. AI agents helped update pipelines, launch paired runs, compare results, and recommend whether each was safe to migrate. Once Ray Data was stable, we made it the platform default and rolled it out tier by tier, from lower-impact projects to the most critical, monitoring training time, GPU utilization, and failures.

### Shuffling and Reproducibility

Shuffling and reproducibility matter for developing models. If data order changes unpredictably between runs, it's hard to tell whether a metric moved because of the model or because of noise, so shuffling had to be reproducible. Ray Data can shuffle at four levels, and we enable file and buffer shuffling by default while keeping stronger levels opt-in.

| Level | What it randomizes | Platform default | Trade-off |
| :---- | :---- | :---- | :---- |
| File | The order in which input files are read | Enabled | Low cost, but coarse-grained |
| Buffer | Rows within a worker's shuffle buffer | Enabled | Row-level randomness, but more worker memory |
| Block | The order of blocks | Opt-in | Randomness at block granularity, but more object store pressure |
| Global | Rows across the dataset | Opt-in | Broadest mixing, but expensive in memory and data movement |

File and buffer shuffling together approximate Petastorm's row-group and within-row-group shuffling when file and buffer sizes are comparable to row-group sizes.

**Making runs reproducible.** For seeded runs we also enable `preserve_order`, so blocks are consumed in a deterministic order with the tradeoff of additional object-store pressure. The pressure can be managed by tuning concurrency, object-store memory, and the number of blocks.

**A subtle epoch bug.** If every epoch replays the same data order, the model sees the same batches in the same sequence each time and loses the randomness that shuffling is meant to provide, which can hurt convergence and generalization. We wanted a different order each epoch, but the same order for a given epoch across runs, so experiments stay comparable.

*Expected:*

| Run | Epoch 1 | Epoch 2 | Epoch 3 |
| :---- | :---- | :---- | :---- |
| Run A | X | Y | Z |
| Run B | X | Y | Z |

*Observed in our Ray Data and Lightning integration:*

| Run | Epoch 1 | Epoch 2 | Epoch 3 |
| :---- | :---- | :---- | :---- |
| Run A | X | X | X |
| Run B | X | X | X |

We observed that runs were repeatable, but every epoch repeated the same order (Ray 2.37 version). We fixed it by deriving the seed from the epoch (`base_seed + epoch`), which keeps runs repeatable while varying the order each epoch. Newer Ray Data versions handle this natively with `reseed_after_execution`.

### Reliability Issues

Some of the reliability issues we encountered along the way were:

- **Mid-epoch validation hangs.** Each Ray Data dataset runs under its own executor, and we found that Ray doesn't coordinate CPU use between them. When validation started mid-epoch, the suspended training executor stayed alive with its object-store budget full and its read tasks parked on every core. Validation's read tasks had no CPUs, so neither validation nor training could proceed. We fixed this by reserving CPU capacity for validation.  
- **GPU idling before training.** Some jobs sat idle because the object store filled while Ray Data was materializing blocks, before the training loop started consuming them. We gave the object store more headroom and watched how many blocks were in flight.  
- **Metadata fetch hangs.** Before Ray 2.50, Parquet reads fetched footer metadata for every file up front. With tens or hundreds of thousands of files, that flooded storage with requests and training never started. We fixed it by implementing a custom metadata provider. Ray 2.50 onwards removed the per-file fetch.  
- **Disk spillage after validation.** When Lightning stopped pulling validation batches at `limit_val_batches`, that signal never reached Ray Data, which kept reading ahead until its memory budget was full. The unconsumed blocks stayed pinned in the object store and accumulated with every validation pass until training spilled to disk. We fixed this by applying the limit inside the dataset with `Dataset.limit()`, so Ray Data stops reading once the required rows have been produced.

### Finding and Fixing the Performance Bottleneck

Next, let’s look at the training performance. Performance with default Ray Data was mixed: on Ray 2.37, roughly 40% of the benchmarked runs trained more slowly than with Petastorm, and about half showed lower GPU utilization.

Our first hypothesis was storage. Staging compressed Parquet files on local disk made no measurable difference to throughput, and neither did shuffling inside `map_batches` instead of using the local shuffle buffer. The expensive work was happening after the read.

Profiling various production workloads showed us where the bottleneck was. Collating NumPy arrays into Torch tensors (32–48% of batch latency) and converting Arrow to NumPy (18–25%) together took 50–70% of per-batch data-pipeline time, leaving the GPU idle for up to about 400 ms per step. List columns were especially costly: conversion created per-row Python objects under the GIL, and all of it ran on the training thread. We had parallelized I/O, but batch preparation was still on the GPU's critical path.

Upgrading Ray wasn't an option for us at the time, because newer versions require a newer Python than our environment, so we fixed this within Ray 2.37. Three changes moved batch preparation off the critical path:

1. **Faster conversion.** Request PyArrow batches (`batch_format="pyarrow"`) and build tensors directly from Arrow's flat value buffers instead of converting list columns row by row. For non-null, single-chunk numeric data the tensors are views over Arrow's memory, so nothing is copied. Nested types fall back to the generic path.  
2. **A background producer thread.** Ray iteration and conversion run on a dedicated thread, so while the GPU trains on batch N, batch N+1 is already being prepared. This overlaps with GPU compute because the heavy conversion and copy work releases the GIL. Prepared batches wait in a bounded queue.

![Two sequence diagrams. On the left, a single-threaded training worker fetches an Arrow block from the object store, preps the batch, sends it to the GPU, and trains, with batch preparation on the critical path. On the right, a separate producer thread fetches and preps batches into a queue while the main thread sends batches to the GPU and trains in parallel.](./background-producer-batch-preparation.png)

*Figure 4: Batch preparation moves from the training loop into a background producer that runs in parallel with the GPU.*

3. **Pinned memory.** The producer copies each batch into pinned (page-locked) host memory. That lets Lightning transfer it to the GPU with a non-blocking copy, so the training thread doesn't wait for the transfer.

Newer Ray Data versions include several optimizations for this workflow, and we plan to evaluate them.

### Results

With default Ray Data, as we saw earlier, roughly two-thirds of the pipelines we benchmarked trained faster than on Petastorm. Optimization helped on both sides: pipelines that were slower than Petastorm overtook it, and those already faster gained more throughput. Figure 5 shows six examples.  

![Bar chart of training time for six pipelines, comparing Petastorm, Ray Data without optimization, and Ray Data with optimization (lower is better). Arrows and percentages mark each pipeline's change relative to Petastorm.](./training-time-ray-data-vs-petastorm.png)

*Figure 5: Training time (lower is better) for six production pipelines. Percentages show the change relative to Petastorm.*

Pipeline 2 went from 28% slower than Petastorm to 55% faster, and pipeline 5 from 22% slower to 26% faster. Pipeline 3, already faster by default, ended 52% faster. Once optimized, all six beat Petastorm by at least 8% to up to 66%. The same optimizations raised throughput by about 51–52% on two of our largest pipelines already running on Ray Data, cutting one epoch from 18 hours to 12\.

GPU utilization (Figure 6\) tells a similar story. Default Ray Data left it below Petastorm on pipelines 1, 2 and 5, and optimization raised it on five of the six (pipeline 5: 42% to 73%). Pipelines 1 and 2 still sit below Petastorm despite training 66% and 55% faster. This is because GPU utilization only measures how often the GPU is running kernels, so a GPU can look busy while stalled on data or communication. For data-bound workloads like ours, training time is the better signal which is why we treated GPU Utilization as a soft signal.  

![Bar chart of GPU utilization for six pipelines, comparing Petastorm, Ray Data without optimization, and Ray Data with optimization. Arrows and percentages mark each pipeline's change relative to Petastorm.](./gpu-utilization-ray-data-vs-petastorm.png)
*Figure 6: GPU utilization for the same six pipelines. Percentages show the change relative to Petastorm.*

---

## Key Takeaways

- **Tune Ray Data for the actual workload.** Block size, concurrency, and memory settings depend on dataset size and row characteristics. One configuration change, a larger block size, gave us a 2.1× speedup on its own.  
- **Use Ray Data's logs and metrics.** They were essential for diagnosing reliability, performance, and utilization problems inside the data pipeline.  
- **Watch the number of blocks in flight.** Higher concurrency means more in-flight blocks, which increases object store pressure and can trigger spilling.  
- **Go below configuration when you need to.** Ray's flexibility let us make targeted changes to the scheduling loop and the training data path, and then tune configuration on top.  
- **Measure useful work, not just utilization.** Training time and SM active described data-bound workloads more accurately than GPU utilization.

---

## Conclusion

Moving feature preprocessing and data loading to Ray Data removed two of the last non-Ray stages from Michelangelo's training path. Native Transform turned preprocessing into a small PyTorch module that is fitted at scale on Ray Data and served together with the model, and it does the work with a fraction of the compute Spark needed. The Ray Data loader decoupled data reads from GPU workers and, once we moved batch preparation off the critical path, made training faster across our production pipelines. Ray now runs distributed data processing, training, and batch inference in Michelangelo.

Next, we plan to upgrade to the latest Ray Data release for upstream performance and memory improvements, evaluate aggregation performance on larger datasets, explore autoscaling so that Ray Data resources follow workload demand, and try Ray Data's asynchronous execution features.

For how these components fit into training Uber Eats recommendation models end to end, see our companion post, [PyTorch-Native Feature Transformation and Training Framework for Uber Eats Recommendation](/blog/pytorch-native-recommendation-training). Michelangelo is open source, and you can learn more and contribute at [michelangelo-ai.org](https://michelangelo-ai.org/).

---

## Acknowledgements

This work was a team effort. We'd like to thank Bekzat Abdulla, Peng Zhang, Yun Zhang, Ray Gao, Di Yu, Evelyn Liu, Xandra Zhu, Zhitao Li, Viv Keswani, and other members of the Michelangelo team. We also thank the Anyscale team for their collaboration.

---

*Apache®, Apache Spark™, Apache Arrow™, and their logos are registered trademarks or trademarks of the Apache Software Foundation in the United States and/or other countries. No endorsement by the Apache Software Foundation is implied by the use of these marks.*

*Kubernetes® is a registered trademark of the Linux Foundation in the United States and other countries.*

*NVIDIA® is a trademark and/or registered trademark of NVIDIA Corporation in the U.S. and other countries.*

*PyTorch, the PyTorch logo, and any related marks are trademarks of The Linux Foundation.*

*Ray® is a trademark of Anyscale, Inc.*

---

## Notes for Paul and co-authors (remove before publishing)

- **Byline:** Ke Chen and Arushi Arora were the Ray Summit presenters. Confirm the author list and order, and whether Paul is credited.  
- **Scheduling loop numbers:** 4.2× is the end-to-end runtime gain (23 h to 5.5 h). The 1.7× on the deep-dive slide is the per-round loop time (5.59 s to 2.96 s). The post uses the end-to-end number in the table and the round times in the text, and doesn't quote 1.7×.  
- **Optimization order:** the table follows the runtime sequence on the Ray Summit slide (23 h → 5.5 h → 4 h → 1.9 h → 1.5 h). The PyTorch Conference slide and the V1 doc list the same gains in a different order.  
- **Internal Ray branch:** the scheduling loop fix is in an internal branch. Confirm what can be said publicly, and link the upstream PR if it's being contributed.  
- **Spark comparison:** 19× is CPU time normalized per week of data (Spark 9,600 CPUs × 12 h for 18 weeks; Ray 800 CPUs × 11 h for 26 weeks). The raw CPU-time ratio is about 13×. 3× memory is a raw comparison (77 TB vs. 26 TB).  
- **Migration scope:** "spans more than 150 projects and 1,000 pipelines" follows the scale slide. Confirm whether to say how many pipelines have already migrated.  
- **8–66%:** add benchmark context (workloads, hardware, Ray version) if the publishing review asks for it.  
- **Code snippets:** the YAML is illustrative (invented feature names), and the `map_batches` call is simplified from the Native Transform SDK. Check both against the public repository.  
- **Internal names:** confirm that "Uber Eats home feed GenRec" and the workload numbers are approved for external use. The post avoids the internal names CFS and Neuropod.  
- **Figures:** export from the Ray Summit deck after publication approval. Each placeholder gives the slide number.  
- **Ray Summit recording:** add a link if one is published.
