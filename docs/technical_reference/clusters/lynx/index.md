---
title: Lynx cluster
description: Access and use of the Lynx cluster.
---

# Lynx cluster

The Lynx cluster is maintained by Mila and the University of Laval.

!!! warning "The access is still restricted"
    You will be able to connect to Lynx soon! (but not yet)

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

**Jobs:**

* The time limit is 24h (*i.e.* each job can run 24h max).
* There is no preemption on this cluster.

**Nodes:**

* There is no Internet on the compute nodes.

**The cluster is currently being tuned:**

* The cluster is currently evolving: there will be frequent maintenance, updates and improvements.
* You can help us by giving your feedback if you encounter any bug: contact [IT Support](https://mila-iqia.atlassian.net/servicedesk/customer/portal/5) or send a message on [#lynx-cluster](https://mila-umontreal.slack.com/archives/C0BNAU1RLUB) on Slack. Thank you!
