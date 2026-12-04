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

!!! tip "Try lynx.stacc.site as hostname if the given one does not work."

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

**Jobs:**

* The time limit is 24h (*i.e.* each job can run 24h max).
* There is no preemption on this cluster.

**Nodes:**

* There is no Internet on the compute nodes.

**The cluster is currently being tuned:**

* The cluster is currently evolving: there will be frequent maintenance, updates and improvements.
* You can help us by giving your feedback if you encounter any bug: contact [IT Support](https://mila-iqia.atlassian.net/servicedesk/customer/portal/5) or send a message on [#lynx-cluster](https://mila-umontreal.slack.com/archives/C0BNAU1RLUB) on Slack. Thank you!
