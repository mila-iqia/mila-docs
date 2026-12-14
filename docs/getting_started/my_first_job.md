---
title: Run Your First Job
description: >-
  Run your first job on the cluster with PyTorch using `mila code` and VSCode on
  a GPU compute node.
  #__skill-mila-run-jobs
skills:
  - __skill-mila-run-jobs
---

# Run Your First Job

<nav class="progress-track" aria-label="Getting started progression">
    <div class="progress-step is-done">
        <div class="progress-marker"><a href="../cluster_access">✓</a></div>
        <div class="progress-label"><a href="../cluster_access">Enable your cluster access</a></div>
    </div>
    <div class="progress-step is-done">
        <div class="progress-marker"><a href="../mfa">✓</a></div>
        <div class="progress-label"><a href="../mfa">Set up MFA</a></div>
    </div>
    <div class="progress-step is-done">
        <div class="progress-marker"><a href="../connect_to_the_cluster">✓</a></div>
        <div class="progress-label"><a href="../connect_to_the_cluster">Connect to the cluster</a></div>
    </div>
    <div class="progress-step is-current">
        <div class="progress-marker" aria-current="step"><a href="../my_first_job">4</a></div>
        <div class="progress-label"><a href="../my_first_job">Run your first job</a></div>
    </div>
    <div class="progress-step">
        <div class="progress-marker"><a href="../train_first_model">5</a></div>
        <div class="progress-label"><a href="../train_first_model">Train your first model</a></div>
    </div>
    <div class="progress-step">
        <div class="progress-marker"><a href="../mila_local_agent">6</a></div>
        <div class="progress-label"><a href="../mila_local_agent">Use Mila local agent</a></div>
    </div>
</nav>

This guide covers running a first job on the Mila cluster. Create a minimal
PyTorch project that checks CUDA and GPU availability, and develop on the
cluster using [VSCode](https://code.visualstudio.com/) on a compute node via the [`mila
code`](https://github.com/mila-iqia/milatools) command from
[milatools](https://github.com/mila-iqia/milatools).

!!! success "VSCode or compatible editor"

    The `mila code` command opens [VSCode](https://code.visualstudio.com/) (or a
    compatible editor such as Cursor) on a compute node. [Install
    VSCode](https://code.visualstudio.com/Download) on a personal computer
    before starting.

!!! tip "Recommended Skill for this task"
    If you are using an agent for this step, check out [this Skill](https://raw.githubusercontent.com/mila-iqia/skills/refs/heads/master/mila-tools/skills/mila-run-jobs/SKILL.md).

## What this guide covers

* Open VSCode on a compute node with one GPU using `mila code`.
* Create a minimal PyTorch project with `pyproject.toml` and `main.py`.
* Run the script with `uv run python main.py` in VSCode.

---

## Open VSCode on a compute node

### Create the project directory on the cluster

From a **personal computer**, create the project directory on the cluster so
that `mila code` can open it (the path is on the cluster):

```bash
ssh mila 'mkdir -p CODE/my_first_job'
```

### Start VSCode on a GPU node

Run `mila code` with allocation options to request one GPU. This allocates a
compute node and opens VSCode in a project path; everything after `--alloc` is
passed to Slurm:

```bash
mila code CODE/my_first_job --alloc --gres=gpu:1 --cpus-per-task=2 --mem=16G --time=01:00:00
```

<div class="result" style="border:None; padding:0" markdown>
``` linenums="0"
[17:35:21] Checking disk quota on $HOME...                                                                                                disk_quota.py:31
[17:35:27] Disk usage: 85.34 / 100.00 GiB and 794022 / 1048576 files                                                                      disk_quota.py:211
[17:35:29] (mila) $ cd $SCRATCH && salloc --gres=gpu:1 --cpus-per-task=2 --mem=16G --time=01:00:00 --job-name=mila-code                   compute_node.py:293
salloc: --------------------------------------------------------------------------------------------------
salloc: # Using default long partition
salloc: --------------------------------------------------------------------------------------------------
salloc: Granted job allocation 8888888
[17:35:30] Waiting for job 8888888 to start.                                                                                              compute_node.py:315
[17:35:31] (localhost) $ code --new-window --wait --remote ssh-remote+cn-a003.server.mila.quebec /home/mila/u/username/CODE/my_first_job  local_v2.py:55
```
</div>

Wait until the allocation is granted and VSCode opens, connected to a shell on
the compute node.

??? question "VSCode stuck on "Opening Remote..."?"

    If VSCode appears to hang while connecting, it may be waiting for an OTP
    code in a hidden terminal. Enable **Remote.SSH: Show Login Terminal** in
    VSCode settings to make the prompt visible:

    1. Open the Command Palette (**Ctrl+Shift+P** / **Cmd+Shift+P**).
    2. Run **Preferences: Open Settings (UI)**.
    3. Search for `remote.SSH.showLoginTerminal` and enable it.

    Re-run the `mila code` command after enabling the setting.

## Run a script in VSCode

### Create the project files

In VSCode, create the following two files in the project folder (e.g. in the
explorer or via **File → New File**). The files live on the compute node.

=== "main.py"

    ```py title="main.py"
    --8<-- "docs/examples/frameworks/pytorch_setup/main.py"
    ```

=== "pyproject.toml"

    ```toml title="pyproject.toml"
    --8<-- "docs/examples/frameworks/pytorch_setup/pyproject.toml"
    ```

### Run the script in the VSCode terminal

Open the integrated terminal in VSCode (**Terminal → New Terminal**). You are on
the compute node. From the project directory, run:

```bash
uv run python main.py
```

<div class="result" style="border:None; padding:0" markdown>
``` linenums="0"
Using CPython 3.12.11
Creating virtual environment at: .venv
Installed 28 packages in 12.08s
PyTorch built with CUDA:         True
PyTorch detects CUDA available:  True
PyTorch-detected #GPUs:          1
    GPU 0:      Quadro RTX 8000
```
</div>

The output should confirm that PyTorch is built with CUDA and detects the GPU.
When done, close VSCode and press **Ctrl+C** in the terminal to end the `mila
code` session and relinquish the allocation.

---

## Key concepts

`mila code`
:   Allocates a compute node and opens VSCode on it. Use for interactive
    development and running scripts with a full editor and terminal.

---

## Next step

<div class="grid cards" markdown>

-   [:material-run-fast:{ .lg .middle } __Train Your First Model__](train_first_model.md)
    { .card }

    ---
    Train your first ResNet18 model on CIFAR-10 on a single GPU using `sbatch`.

&nbsp;

</div>
