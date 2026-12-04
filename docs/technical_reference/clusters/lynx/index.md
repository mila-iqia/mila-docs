---
title: Lynx cluster
description: Access and use of the Lynx cluster.
---

# Lynx cluster

The Lynx cluster is maintained by Mila and the University of Laval.

## Connection

The accounts and [MFA](../../../getting_started/mfa.md) used to connect to the Lynx cluster are the same as the [Mila cluster](../mila/index.md) ones. This cluster is also accessible to some startups.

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

!!! tip "Try `lynx.stacc.site` as hostname if the given one does not work."

## Nodes

| GPU Model | # | VRAM | Recommended use |
| --------- | - | ---- | ------- |
| B200 | 168 (21 nodes x 8) | 180GB | Great for large model training/distributed jobs |
| RTX6000 | 96 (12 nodes x 8) | 96GB | Good for 1-GPU inference, RL, simulation and graphics |

## Storage

| Path | Quota | Usage |
| ---- | ----- | ----- |
| `$HOME` | 100GB | Personal user space; specific libraries, code, binaries |
| `$SCRATCH` | 5TB | Temporary job results; processed datasets; optimized for small files |

## Specifics

### Jobs specifics

* The time limit is 24h (*i.e.* each job can run 24h max).
* There is no preemption on this cluster.

### Nodes specifics

* There is no Internet on the compute nodes.

### Environment variables

!!! warning "The environment of the submission shell is not forwarded to the compute node (details below)."

Slurm is configured on Lynx to start every job with `--export=NONE`, unlike the Mila cluster, configured with `--export=ALL`: the
environment of the submission shell is not forwarded to the compute node. The
job script also runs non-interactively, so `~/.bashrc` is not read. Variables
exported in a terminal, defined in `~/.bashrc` or set by `module load` before
submitting are therefore not available inside a job.

!!! do "Best practice: Declare each variable the job uses in the job script"

    ```bash
    export VARIABLE_NAME=<variablecontent>
    ```

    or activate a virtual environment:

    ```bash
    source my/.venv/bin/activate
    ```

!!! warning "Not recommended: Add `#SBATCH --export=ALL` to the script"

    This forwards the whole environment of the shell that submitted the job, so the job then depends on the state of that shell: shell configuration, loaded modules, previously exported variables. The job becomes harder to reproduce and to
    debug, and unrelated variables such as credentials are forwarded to the compute node.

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

??? info "Variables already initialized and not"

    Most crucial variables are still initialized:

    | Category | Variables | Typical use |
    | -------- | --------- | ----------- |
    | Slurm variables | `SLURM_*` such as `SLURM_JOB_ID` | Adapt the script to the allocation: job ID for logs and checkpoints, node and task counts for distributed launches |
    | Cluster-related variables | `HOME`, `USER` and `SCRATCH` | Reference the account and its storage in paths, e.g. `$SCRATCH/dataset`, `$HOME/.venv` |

    The variables most often declared manually are:

    | Category | Variables | Typical use |
    | -------- | --------- | ----------- |
    | Paths | `PATH`, `LD_LIBRARY_PATH`, `CPATH`, `LIBRARY_PATH`, `PKG_CONFIG_PATH` | Locate custom binaries and libraries |
    | Compilers | `CC`, `CXX`, `FC`, `CUDA_HOME` | Build packages with the expected toolchain |
    | Python | `VIRTUAL_ENV`, `PYTHONPATH`, `UV_PROJECT_ENVIRONMENT` | Use a virtual environment or local packages |
    | Credentials | `WANDB_API_KEY`, `HF_TOKEN`, `GITHUB_TOKEN` | Authenticate to external services |
    | Caches | `HF_HOME`, `TORCH_HOME`, `XDG_CACHE_HOME`, `MPLCONFIGDIR` | Keep caches out of `$HOME` |
    | Project | `PROJECT_NAME`, `RUN_ID`, dataset paths | Anything defined in `~/.bashrc` must be re-declared |

### New cluster

**The cluster is currently being tuned:**

* The cluster is currently evolving: there will be frequent maintenance, updates and improvements.
* You can help us by giving your feedback if you encounter any bug: contact [IT Support](https://mila-iqia.atlassian.net/servicedesk/customer/portal/5) or send a message on [#lynx-cluster](https://mila-umontreal.slack.com/archives/C0BNAU1RLUB) on Slack. Thank you!
