---
title: Lynx cluster
description: Access and use of the Lynx cluster.
---

# Lynx cluster

The Lynx cluster is created in partnership between Mila and Université Laval and with support from [Innovation, Science and Economic Development Canada (ISED)](https://ised-isde.canada.ca/site/ised/). It has a Slurm scheduler and is well-suited for:

* **Large-scale model training and fine-tuning**, including large language models (LLMs) and multimodal models.
* **Distributed training across multiple GPUs or nodes**, leveraging high-performance interconnects.
* **Model inference and evaluation**, including experiments requiring substantial GPU memory.
* **Large-scale experimentation**, including hyperparameter searches and parallel evaluation workloads.

## Connection

The accounts and [MFA](../../../getting_started/mfa.md) used to connect to the Lynx cluster are the same as the [Mila cluster](../mila/index.md) ones. This cluster is also accessible to some startups.

=== "Connection with a configuration file"
    The recommended SSH configuration is:

    ``` title="~/.ssh/config"
    Host lynx
            User <milausername>
            Hostname lynx.mila.ai
            PreferredAuthentications publickey,keyboard-interactive
            Port 22
            IdentityFile ~/.ssh/<your_ssh_key>
    ```

    After adding it to your `~/.ssh/config` file, you will be able to log in
    to the cluster with:

    ```bash
    ssh lynx
    ```

=== "Connection without preconfiguration"
    Connect to the cluster with:

    ```bash
    ssh <milausername>@lynx.mila.quebec
    ```

!!! tip "Try `lynx.stacc.site` as hostname if the given one does not work."

## Nodes

| GPU Model | # | VRAM | Recommended use |
| --------- | - | ---- | ------- |
| B200 | 168 (21 nodes x 8) | 180GB | Great for large model training/distributed jobs |
| RTX6000 | 96 (12 nodes x 8) | 96GB | Good for 1-GPU inference, RL, simulation and graphics |

## Network

High-performance InfiniBand NDR 400gbps interconnect for communication between nodes.

## Storage

The cluster has a 2Po Lustre filesystems. Below are more details about the storage spaces:

| Path | Quota | Usage |
| ---- | ----- | ----- |
| `$HOME` | 100GB | Personal user space; specific libraries, code, binaries |
| `$SCRATCH` | 5TB | Temporary job results; processed datasets; optimized for small files |

## Specifics

### Jobs specifics

* The time limit is 24h (i.e. each job can run 24h max).
* There is no preemption on this cluster.

### Nodes specifics

* There is no Internet on the compute nodes.

### Environment variables

!!! warning "The environment of the submission shell is not forwarded to the compute node (details below)."

Slurm is configured on Lynx to start every job with `--export=NONE`, unlike the Mila cluster, configured with `--export=ALL`: the
environment of the submission shell is not forwarded to the compute node. The
job script also runs non-interactively, so `~/.bashrc` is not read. Variables
exported in a terminal or defined in `~/.bashrc` before submitting are therefore not available inside a job.

!!! do "Best practice: Define environment inside the job script"

    Activate virtual environments *inside* the job script:

    ```bash
    source my/.venv/bin/activate
    ```

    and explicitly define other environment variables your job uses within the script:

    ```bash
    export VARIABLE_NAME=<variablecontent>
    ```

!!! info "Not recommended"
    A behaviour more similar to other clusters can be obtained with `#SBATCH --export=ALL`. However, this has the long-standing side-effect of propagating environment variables that may not be relevant or even correct across nodes; and entangles the environments of nodes such as login nodes into the compute node's. The job becomes harder to reproduce and debug, and it is less self-documenting.

Below is an example of a typical job script on Lynx:

```bash title="job.sh"
#!/bin/bash
#SBATCH --job-name=my-job
#SBATCH --nodes=1

# The environment is not inherited: declare everything the job uses
export PATH="$HOME/.local/bin:$PATH"
source "$HOME/projects/my-project/.venv/bin/activate"
export WANDB_API_KEY=$(cat "$HOME/.secrets/wandb_api_key")  # never hardcode keys!!
export HF_HOME="$SCRATCH/hf-cache"

python train.py
```

??? info "Commonly-used environment variables to consider"

    | Category | Variables | Typical use |
    | -------- | --------- | ----------- |
    | Paths | `PATH`, `LD_LIBRARY_PATH`, `CPATH`, `LIBRARY_PATH`, `PKG_CONFIG_PATH` | Generally should be set or modified inside the job-script. |
    | Compilers | `CC`, `CXX`, `FC`, `CUDA_HOME` | Generally should be set inside the job-script. |
    | Python-related | `VIRTUAL_ENV`, `PYTHONPATH`, `UV_PROJECT_ENVIRONMENT` | Some of these are modified by virtual environment activations, or created by UV, or hacks to make Python find a package. Environments are best activated inside the job-script. |
    | Credentials | `WANDB_API_KEY`, `HF_TOKEN`, `GITHUB_TOKEN` | Sensitive information. May require use of `--export=WANDB_API_KEY,HF_TOKEN,GITHUB_TOKEN` (for example). |
    | Caches | `HF_HOME`, `TORCH_HOME`, `XDG_CACHE_HOME`, `MPLCONFIGDIR` | <ul><li>If there is a conventional place for these, export within the job-script;</li><li>Otherwise use `--export=HF_HOME,TORCH_HOME` and similar.</li></ul> |
    | Project-related | `PROJECT_NAME`, `RUN_ID`, `dataset paths` | Either <ul><li>`export PROJECT_NAME=Project` within the job-script for unchanging variables</li><li>or use `--export=RUN_ID=RunID` for variables frequently modified.</li></ul> |

    Slurm variables (`SLURM_*` such as `SLURM_JOB_ID`) and cluster-related variables (`HOME`, `USER` and `SCRATCH`) are still available.

### The cluster is currently being tuned

* The cluster is currently evolving: there will be frequent maintenance, updates and improvements.
* You can help us by giving your feedback if you encounter any bug: contact [IT Support](https://mila-iqia.atlassian.net/servicedesk/customer/portal/5) or send a message on [#lynx-cluster](https://mila-umontreal.slack.com/archives/C0BNAU1RLUB) on Slack. Thank you!
