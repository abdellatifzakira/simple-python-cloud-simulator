# Cloud Scheduling Framework

A native Python simulation and benchmarking framework for studying cloud and cloud-edge task scheduling across heuristic baselines and reinforcement learning (RL) agents. It supports both independent tasks and DAG-based workflows with optional network-transfer modeling, discrete-time execution, and decoupled scheduling interfaces.

---

## Architecture & Execution Loop

### High-Level Workflow

1. **Workload Generation:** Produces independent task sets or DAG jobs with arrival times, SLA deadlines, resource needs, instructions, and edge data weights.
2. **Infrastructure Generation:** Builds a fully connected server farm with servers, VMs, bandwidth links, and power-model parameters.
3. **Experiment Orchestration (`Experiment`):** Runs schedulers sequentially against identical configurations, handles training before evaluation for RL agents (with optional train/test workload separation), and outputs terminal reports and plots.
4. **Evaluation & Validation:** Audits invariants, compares metrics, and enforces non-exploratory testing.

### Discrete-Time Tick

At simulation time $t_k = k\Delta t$, a step executes the following sequence:

1. Process job arrivals and recompute `READY` tasks.
2. Run the scheduler on the ready batch (placement into server queues).
3. Execute queued tasks on every server (VM admission).
4. Update pending counts, running tasks and finished jobs.
5. Advance time: $t \leftarrow t + \Delta t$.
6. Advance every VM over the elapsed tick (equal-share processor sharing, exact finish times).
7. Collect metrics.
8. Process network transfers (if `network_overhead_enabled=True`).

Termination occurs when there is no remaining workload, no running task, no `READY` task, and no pending task.

### Important Architectural Distinctions

* **Scheduler vs. Server:** Placement is a proposal; admission and queueing happen at the server.
* **Queued vs. Running:** Assignment moves a task to `QUEUED`, not immediately to `RUNNING`.

---

## System & Domain Modeling

### Workload & DAG Model

* **Job ($j \in J$):** Task set $T_j$, arrival time $t_j$, SLA deadline, and optional DAG $G = (V, E)$.
* **Edges:** Directed dependencies $e = (i, j, w)$ where $w$ is parent-to-child data transfer volume.
* **Tasks:** Characterized by CPU requirement ($R_{\text{CPU}}$), RAM requirement ($R_{\text{RAM}}$), size ($R_{\text{SIZE}}$), instruction count ($I$), parent set, job ID, server assignment, and status.

### Task Lifecycle

$$
\text{INITIALIZED} \rightarrow \text{READY} \rightarrow \text{QUEUED} \rightarrow \text{RUNNING} \rightarrow \text{FINISHED}
$$

Cross-task notifications decrement each child's unfinished-parent counter on completion; once zero and data-ready, the task becomes eligible for execution.

### Infrastructure Hierarchy

$$
\text{Server Farm} \rightarrow \text{Servers} \rightarrow \text{Virtual Machines (VMs)}
$$

* **VMs:** CPU/RAM capacity, compute power (instructions/s), concurrency limit, parent server, and execution stats.
* **Servers:** CPU/RAM/storage capacities, compute power, virtual resource quota, task queue, hosted VMs, and allocation modes.
* **Server Farm:** Fully connected server graph with pairwise bandwidths and the network manager.

### Feasibility & Execution Constraints

* **Server execution check:** $R_{\text{CPU}}^i \le \max_{k \in VM_j} C_{\text{CPU}}^k, \quad R_{\text{RAM}}^i \le \max_{k \in VM_j} C_{\text{RAM}}^k$

* **Server reception check:** $R_{\text{SIZE}}^i \le C_{\text{storage}}^{j,\text{avail}}$

* **Data availability (with floating-point tolerance $\epsilon$):** $\sum_{p \in P_i} Rq_p^i + \epsilon \le Sd_s^i + Rd_s^i$

  In other words, the total data required by task $i$ from its parent tasks is at most the sum of the data for task $i$ already saved on server $s$ and the data for task $i$ received by server $s$, within a small floating-point tolerance. (Local parent-child placement skips inter-server data transfer.)

* **VM dispatch check:** Before executing task $i$ on VM $k$, the VM verifies three feasibility conditions:

  * **Available CPU:** $R_{\text{CPU}}^{i} \le C_{\text{CPU}}^{k,\text{avail}}$
  * **Available RAM:** $R_{\text{RAM}}^{i} \le C_{\text{RAM}}^{k,\text{avail}}$
  * **Concurrency limit:** $N_{k}^{\text{active}} + 1 \le N_{k}^{\text{max}}$

  Only when all three conditions hold is the task dispatched to VM $k$; otherwise, it remains queued in the server.

* **CPU sharing:** Tasks hosted on the same VM share its compute capacity equally (egalitarian processor sharing); a task's CPU request only governs admission, not speed.
* **Server power consumption follows:** $P = P_{\text{static}} + \alpha u^{\beta}$, where $u$ is the server CPU utilization, expressed as a percentage.

---

## Scheduling Families

| Family / Scheduler | Mechanism |
| :--- | :--- |
| **Round Robin (RR)** | Cyclic feasible server assignment |
| **Least Loaded (LL-CPU)** | Lowest current CPU/queue load |
| **DLAS-Naive** | Prioritizes parent data locality |
| **DLAS-Balanced** | Blends locality and load balance |
| **Energy Aware (EAS)** | Lowest incremental power cost $\Delta P$ |
| **Random Agent (RA)** | Uniform random feasible server |
| **Double DQN (DDQN)** | Scores every (task, server) pair at once from the current state snapshot and picks the highest-scoring server for each task independently. |
| **Sequential DQN (SDQN)** | Builds the batch assignment step by step, conditioning each server choice on earlier picks and an evolving internal view of remaining server capacity rather than treating tasks as isolated slots. |

---

## In Progress

Some experimental results are presented in the following sections. Further corrections, updates, and additional experimental results may be added to the [`post-audit-changes`](https://github.com/abdellatifzakira/simple-python-cloud-simulator/tree/post-audit-changes) branch as the project continues to evolve.

## 1. Experimental Results

### 1.1 Dependent Tasks

The following figures show the scheduling results obtained with dependent tasks.

![Dependent Tasks - Result 1](images/dag/1st.png)

![Dependent Tasks - Result 2](images/dag/2nd.png)

![Dependent Tasks - Result 3](images/dag/3rd.png)

![Dependent Tasks - Result 4](images/dag/4th.png)

### 1.2 Independent Tasks

The following figures show the scheduling results obtained with independent tasks.

![Independent Tasks - Result 1](images/no_dag/1st.png)

![Independent Tasks - Result 2](images/no_dag/2nd.png)

![Independent Tasks - Result 3](images/no_dag/3rd.png)

![Independent Tasks - Result 4](images/no_dag/4th.png)

## 2. Experimental Configuration

All schedulers were evaluated using a workload of **850 jobs**, with exponentially distributed inter-arrival times.

| Number of Jobs | Tasks per Job | Mean Inter-Arrival Time |
|---:|---:|---:|
| 500 | 5 | 0.1 seconds |
| 300 | 5 | 0.05 seconds |
| 50 | 5 | 0.01 seconds |

These workloads provide different task arrival rates for evaluating the scheduling algorithms.

## 3. Scheduling Algorithms

| Scheduler | Description |
|---|---|
| **LL-CPU** | Least-Loaded CPU |
| **RR** | Round Robin |
| **RA** | Random Agent |
| **DLAS-Balanced** | Data Locality Aware Scheduler (Balanced mode) |
| **DQN** | Deep Q-Network agent |
| **SDQN** | Sequential Deep Q-Network agent |

## 4. RL Reward Function

For the Load Balancing objective, the RL agents use a reward function based on **CPU load standard deviation (CPU_STD)** across the servers.

The objective is to minimize the dispersion of CPU loads, encouraging a more balanced distribution of tasks.

The reward for each task is calculated as:

The reward for each task is calculated as:

The reward for each task is calculated as:

```math
r_i = -\frac{\sigma_{\text{after}} - \sigma_{\text{before}}}{\max(cpu_i / \overline{C}, \epsilon)}
```

Where:

- $`\sigma_{\text{before}}`$: Standard deviation of server loads before placing the task.
- $`\sigma_{\text{after}}`$: Standard deviation after the placement.
- $`cpu_i`$: CPU requirement of the task.
- $`\overline{C}`$: Mean CPU capacity across the servers.
- $`\epsilon`$: Small positive value preventing division by zero.




**How it works:**

- A positive reward is obtained when placing a task reduces CPU load dispersion.
- A negative reward is obtained when the placement increases CPU load dispersion.
- A zero reward corresponds to no change in dispersion.
- Rewards are clipped to the range [-1, 1].
- Invalid placements, such as selecting an unknown server or a server that cannot accommodate the task, receive a reward of -1.

The reward is evaluated at decision time and uses **committed server loads**, including queued tasks, rather than considering only currently executing tasks.

For tasks belonging to the same batch, placements are evaluated sequentially. Each placement updates the load state used to evaluate the next task.

This makes the reward reflect the immediate impact of each scheduling decision on the overall CPU load balance.
## Training and Reward

Both agents were trained on workloads consisting of independent tasks (no dependencies). Each job contains **5 tasks**.

The training workloads used the following configurations:

| Number of Jobs | Tasks per Job | Mean Inter-Arrival Time |
|---:|---:|---:|
| 100 | 5 | 0.1 seconds |
| 100 | 5 | 0.05 seconds |
| 10 | 5 | 0.01 seconds |

These configurations expose the agents to different job arrival rates, including burstier workloads.

For testing, two larger workloads of **850 jobs each** were used:

- **Interdependent tasks:** Tasks have dependencies, affecting the number of ready tasks available at each time step.
- **Independent tasks:** Tasks have no dependencies.

This provides two testing scenarios to examine how the agents handle different batch sizes and task availability patterns, particularly when task dependencies influence the number of ready tasks.

The reward curves obtained during training are shown below:

![Training reward curves](images/reward.png)

## Caveats and Limitations

The generator guarantees that every task fits on every VM (CPU and RAM). The experiments use round-robin **in-server VM selection** (the server's VM-dispatch policy, not the global scheduler), so results are conditional on that choice; other modes can change absolute results noticeably. Results use a single infrastructure seed.

## Running the Experiments

First, install the required dependencies using:

```bash
pip install -r requirements.txt
```
To run the **interdependent task experiment**, simply execute the `main.py` file:

```bash
python .\main.py
```

To run the **independent task experiment**, set `edge_probability` to `0.0` in `job_test`, then execute `main.py` again using the same command.