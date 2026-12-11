---
title: Mila Technical Documentation
description: Technical documentation for Mila's computing infrastructure.
---

# Mila technical documentation

Welcome to Mila's technical documentation. If this is your first time here, we
recommend you start by checking out the [short quick start guide](getting_started/index.md).

<div class="grid cards" markdown>

-   :material-clock-fast:{ .lg .middle } __Getting started__

    ---

    Learn to log in to the cluster, run your first job, and train your first mode

    [:octicons-arrow-right-24: Getting started](getting_started/index.md)

-   :material-map:{ .lg .middle } __How-tos and Guides__

    ---

    Discover more advanced guides to help you in your research

    [:octicons-arrow-right-24: Learn new things](userguides/index.md)

-   :material-robot:{ .lg .middle } __AI agents__

    ---

    Powercharge your workflow with AI coding tools tailored for Mila researchers

    [:octicons-arrow-right-24: Explore AI agents](ai/index.md)

-   :material-book-open-page-variant:{ .lg .middle } __Technical reference__

    ---

    Find advanced notions to better understand how everything works

    [:octicons-arrow-right-24: Dig deeper](technical_reference/index.md)

    [:octicons-arrow-right-24: About the Mila Cluster](technical_reference/clusters/mila/index.md)

-   :material-hammer-wrench:{ .lg .middle } __Toolbox__

    ---

    Obtain tools for your projects

    [:octicons-arrow-right-24: Browse the tools](toolbox/index.md)

-   :material-account-question:{ .lg .middle } __Get help__

    ---

    Find how to solve your problems

    [:octicons-arrow-right-24: Join us on Slack (#mila-cluster)](https://mila-umontreal.slack.com/archives/CFAS8455H)

    [:octicons-arrow-right-24: Ask your question to IT support](https://mila-iqia.atlassian.net/servicedesk/customer/portal/5)

    [:octicons-arrow-right-24: {% include-markdown "generated_from_config/office_hours_short.md" %}](help/office_hours.md)

-   :material-bookmark:{ .lg .middle } __Cheatsheet__

    ---

    Access a summary of useful commands and notions

    [:octicons-arrow-right-24: Browse the Cheatsheet](_static/2026-05-05_Mila_compute_cheat_sheet_v4.pdf)

    </a>

</div>

{% include-markdown "home/purpose.md" start="<!-- START -->" %}

## Contribution

If you find any errors in the documentation, missing or unclear sections, or would simply like to contribute, please open an issue or make a pull request on the [github page](https://github.com/mila-iqia/mila-docs).

## Acknowledging Mila

{% include-markdown "home/acknowledgement.md" start="<!-- START -->" %}

## Documentation

<!--nav-->
- [Introduction](README.md)
    - [Cheat Sheet](home/cheatsheet.md)
    - [Clusters overview](home/clusters.md)
    - [Acknowledging Mila](home/acknowledgement.md)
    - [About us](home/teams.md)
    - [🔗 Mila intranet](https://intranet.mila.quebec/)
- [Getting started](getting_started/index.md)
    - [Enable your cluster access](getting_started/cluster_access.md)
    - [Set up Multi-Factor Authentication (MFA)](getting_started/mfa.md)
    - [Connect to the cluster](getting_started/connect_to_the_cluster.md)
    - [Run Your First Job](getting_started/my_first_job.md)
    - [Train Your First Model](getting_started/train_first_model.md)
    - [Use Mila local agent](getting_started/mila_local_agent.md)
- [How-tos and Guides](userguides/index.md)
    - Prepare
        - [Logging in to the cluster](userguides/prepare/login.md)
        - [Manage Python Dependencies with uv](userguides/prepare/python_uv.md)
        - [Share data with ACLs](userguides/prepare/sharing_data.md)
        - [Track Experiments with Weights & Biases (WandB)](userguides/wandb.md)
    - Execute
        - [Write code](userguides/code_examples.md)
        - [Launch jobs](userguides/slurm_guide/index.md)
            - [Understand Slurm](userguides/slurm_guide/basics.md)
            - [Submit Jobs Across Clusters with cluv](userguides/slurm_guide/cluv.md)
            - [Monitor and manage jobs](userguides/slurm_guide/monitor_manage.md)
            - [Synchronizing multiple tasks](userguides/slurm_guide/tasks_communication.md)
    - Iterate
        - [Monitoring and optimization](userguides/monitoring.md)
        - [Compute utilization at Mila](userguides/compute_utilization_guidelines/index.md)
            - [Compute Utilization Dashboard](userguides/compute_utilization_guidelines/dashboard.md)
            - [Identifying GPU waste](userguides/compute_utilization_guidelines/profiling.md)
            - [Visualizing usage with Pytorch profiler and Tensorboard](userguides/compute_utilization_guidelines/using_tensorboard_and_pytorch_profiler.md)
        - [Reproducibility and Sharing results](userguides/reproducibility.md)
    - [Minimal Examples](examples/index.md)
        - [Software Setup](examples/frameworks/index.md)
            - [PyTorch Setup](examples/frameworks/pytorch_setup/index.md)
            - [Jax Setup](examples/frameworks/jax_setup/index.md)
            - [Flash Attention Setup](examples/frameworks/flash_attn_setup/index.md)
        - [Distributed Training](examples/distributed/index.md)
            - [Single GPU Job](examples/distributed/single_gpu/index.md)
                - [Single GPU Job with Jax](examples/distributed/single_gpu/single_gpu_jax/index.md)
            - [Multi-GPU Job](examples/distributed/multi_gpu/index.md)
            - [Multi-node Job](examples/distributed/multi_node/index.md)
        - [Good Practices](examples/good_practices/index.md)
            - [Checkpointing](examples/good_practices/checkpointing/index.md)
            - [Weights & Biases (wandb) setup](examples/good_practices/wandb_setup/index.md)
            - [Launch many jobs from same shell script](examples/good_practices/launch_many_jobs/index.md)
            - [Hyperparameter Optimization with Orion](examples/good_practices/hpo_with_orion/index.md)
            - [Launch many tasks on the same GPU](examples/good_practices/many_tasks_per_gpu/index.md)
            - [Launch many jobs using SLURM job arrays](examples/good_practices/slurm_job_arrays/index.md)
        - [Advanced Examples](examples/advanced/index.md)
            - [Multi-Node / Multi-GPU ImageNet Training](examples/advanced/imagenet/index.md)
- [AI agents](ai/index.md)
    - Models (LLM) & Harness
        - [Mila local agent & OpenCode](ai/local_agent.md)
        - [Claude Code](ai/claude_code.md)
    - Context & Skills
        - Mila Docs context
            - [Mila Docs MCP Server](ai/mcp.md)
            - [Mila Docs context](ai/context.md)
        - Skills
            - [Mila Skills overview](ai/mila_skills.md)
            - [Optimize your Experiments](ai/optimization.md)
- [Technical reference](technical_reference/index.md)
    - [Cheatsheet](technical_reference/cheatsheet.md)
    - [Clusters](technical_reference/clusters/index.md)
        - [Mila cluster](technical_reference/clusters/mila/index.md)
            - [Roles and computing resources](technical_reference/clusters/mila/roles_and_resources.md)
            - [Compute nodes](technical_reference/clusters/mila/nodes.md)
            - [Storage](technical_reference/clusters/mila/storage.md)
            - [Partitions](technical_reference/clusters/mila/partitions.md)
            - [Data Transmission](technical_reference/clusters/mila/data_transmission.md)
            - [Monitoring](technical_reference/clusters/mila/monitoring.md)
            - [🔗 Mila intranet](https://sites.google.com/mila.quebec/mila-intranet)
        - [Lynx cluster](technical_reference/clusters/lynx/index.md)
        - [DRAC clusters](technical_reference/clusters/drac/index.md)
        - [PAICE clusters](technical_reference/clusters/paice/index.md)
    - General Theory
        - [What is a computer cluster?](technical_reference/general_theory/cluster_parts.md)
        - [How SSH authentication work](technical_reference/general_theory/ssh_on_clusters.md)
        - [The workload manager](technical_reference/general_theory/batch_scheduling.md)
        - [Processing data](technical_reference/general_theory/data.md)
        - [Software on the cluster](technical_reference/general_theory/software_deps.md)
        - [Portability concerns and solutions](technical_reference/general_theory/portability.md)
        - [Contributing datasets](technical_reference/general_theory/datasets.md)
        - [Slurm overview](technical_reference/general_theory/slurm.md)
        - [Advanced SLURM usage and Multiple GPU jobs](technical_reference/general_theory/multigpu.md)
        - [Multiple Nodes](technical_reference/general_theory/multinode.md)
        - [Why CPU and GPU training runs diverge numerically](technical_reference/general_theory/cpu_gpu_numerical_divergence.md)
- [Toolbox](toolbox/index.md)
    - [🔗 Research Project Template](https://mila-iqia.github.io/ResearchTemplate)
    - [Development](toolbox/development/index.md)
        - [Git LFS](toolbox/development/git_lfs.md)
        - [JupyterHub](toolbox/development/jupyterhub.md)
        - [Visual Studio Code](toolbox/development/VSCode.md)
        - [🔗 cluv](https://mila-iqia.github.io/cluv/)
        - [🔗 milatools](https://github.com/mila-iqia/milatools)
    - [Containers](toolbox/containers/index.md)
        - [Podman](toolbox/containers/podman.md)
        - [Singularity](toolbox/containers/singularity.md)
    - [Experiments Tracking & Tuning](toolbox/experiments/index.md)
        - [Comet](toolbox/experiments/comet.md)
        - [Oríon](toolbox/experiments/orion.md)
        - [Weights & Biases](toolbox/experiments/wandb.md)
        - [🔗 milalib](https://github.com/mila-iqia/milalib)
- [Get help](help/index.md)
    - [IDT Office Hours](help/office_hours.md)
    - [Frequently asked questions (FAQ)](help/faq.md)
    - [Help us help you](help/feedback.md)
