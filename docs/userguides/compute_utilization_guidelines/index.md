---
title: Compute utilization at Mila
description: How the Safety net system tracks compute usage and helps you avoid wasting GPUs.
---

# Compute utilization at Mila

## Before you begin

<div class="grid cards" markdown>

-   [:material-server:{ .lg .middle } __Launch jobs__](../slurm_guide/index.md)
    { .card }

    ---
    Submit and manage jobs on the cluster with Slurm.

&nbsp;

</div>

---

## Compute powers Mila’s success

Compute is central to most research projects at Mila and a key driver of
breakthroughs. Making the most of available capacity is vital to the success
of Mila and its researchers.

Yet, some of Mila's internal compute remains inefficiently used (e.g. idle GPUs
from inefficient jobs) which slows research progress. Raising awareness on
efficient compute usage helps everyone run more experiments and get results
faster.

## What is expected of researchers

As a researcher, you are expected to request the right amount of compute for
your experiments and use allocated resources efficiently. This ensures that
your experiments do not negatively impact fellow researchers who also need
compute resources.

## The “Safety net” system

To ensure everyone benefits from the compute power made available to the
scientific community, the [IDT (Innovation, Development and Technology) team](../../home/teams.md)
has introduced an awareness system designed to prevent unused GPUs by giving
users adequate tools to identify and prevent compute waste.

IDT monitor cluster performance metrics, focusing strictly on hardware telemetry,
never private data or source code. This includes usage reports and notifications, support to help you eliminate compute waste, and an escalation path.

![The "Safety net" system](../../_static/images/safety_net_system.png)

## How IDT may help you

!!! warning "Important"
    Starting January 2027, in cases of critical and persistent underutilization without adjustment despite repeated alerts and offered coaching, temporary cluster access restrictions may be applied manually to protect computing capacity for the entire community.

It can be difficult to estimate how much compute your experiments actually need, or how to make your workload more efficient.
IDT is here to support you with:

- One-on-one expert guidance during [Office Hours](../../help/office_hours.md) or via [Slack](../../help/index.md).
- Support with [tracking and reporting tools](https://sarc.mila.quebec/dash/metrics) to help you understand your compute usage.
- [Standard resources and guides](../../ai/optimization.md) to help you diagnose and improve.

This system has been co-created with the [Mila Research Compute Committee](https://sites.google.com/mila.quebec/mila-intranet/general/copy-of-thematic-committees/research-computing-committee) and
will be improved over time. Thank you in advance for sharing your feedback and
suggestions.

Mila looks forward to seeing you run your projects on its infrastructure.

Let’s put those clusters to work!

---

## Next step

<div class="grid cards" markdown>

-   [:material-trending-up:{ .lg .middle } __Monitor and Optimize Experiments__](../monitoring.md)
    { .card }

    ---
    Understand why metrics matter, plan their collection before a job starts,
    and choose the right tool to optimize both models and resource usage.

-   [:material-newspaper-variant-multiple-outline:{ .lg .middle } __Share results and make research reproducible__](../reproducibility.md)
    { .card }

    ---
    Make cluster experiments reproducible and shareable — environment management, version control, dataset sharing, and research paper distribution.

&nbsp;

</div>
