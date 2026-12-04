# Clusters

## Clusters overview

{% include-markdown "./clusters_table.md" %}

## Which cluster should I use?

Below is a table to help you choose on which cluster submit your jobs.

!!! tip "Try [cluv](https://github.com/mila-iqia/cluv) to easily submit jobs across clusters"
    [cluv](https://github.com/mila-iqia/cluv) is a tool allowing you to
    easily sync your data and submit your code across different clusters. You can use it:

    * if you have no hard restriction on which cluster use, or
    * **along with this table** by defining a subset on clusters on which you want your jobs to run.

    *[A guide is available here.](../../userguides/slurm_guide/cluv/)*

| Clusters | Usage |
| -------- | ----- |
| [Mila](mila/index.md) | Everyday research, development, testing and workloads suited to its available resources |
| [Lynx](lynx/index.md) | Workloads that can benefit from B200 or RTX 6000 GPUs, particularly new training workloads and GPU-memory-intensive experiments |
| [TamIA](paice/index.md#tamia) | Projects requiring H100/H200 GPUs or already established in that environment |
| [Trillium](drac/index.md#trillium) | Large parallel jobs (CPUs or GPUs with trillium-gpu subcluster) |
| [Killarney](paice/index.md#killarney) and [Vulcan](paice/index.md#vulcan) | AI-dedicated workloads |
| [Fir](drac/index.md#fir), [Nibi](drac/index.md#nibi) and [Rorqual](drac/index.md#rorqual) | Flexible mixed workloads |
| [Narval](drac/index.md#narval) | Smaller jobs |
