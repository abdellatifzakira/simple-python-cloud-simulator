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

1. Execute tasks on every server.
2. Update pending queues.
3. Update running tasks.
4. Update completed jobs.
5. Update server-farm state.
6. Process network packets (if `network_overhead_enabled=True`).
7. Increment simulation time.
8. Process job arrivals.
9. Recompute `READY` tasks.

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

* **Server execution check:**

  $$
  R_{\text{CPU}}^i \le \max_{k \in VM_j} C_{\text{CPU}}^k, \quad R_{\text{RAM}}^i \le \max_{k \in VM_j} C_{\text{RAM}}^k
  $$

* **Server reception check:**

  $$
  R_{\text{SIZE}}^i \le C_{\text{storage}}^{j,\text{avail}}
  $$

* **Data availability (with floating-point tolerance $\epsilon$):**

  $$
  \sum_{p \in P_i} Rq_p^i + \epsilon \le Sd_s^i + Rd_s^i
  $$

  In other words, the total data required by task $i$ from its parent tasks is at most the sum of the data for task $i$ already saved on server $s$ and the data for task $i$ received by server $s$, within a small floating-point tolerance. (Local parent-child placement skips inter-server data transfer.)

* **VM dispatch check:** Before executing task $i$ on VM $k$, the VM verifies three feasibility conditions:

  * **Available CPU:** $R_{\text{CPU}}^{i} \le C_{\text{CPU}}^{k,\text{avail}}$
  * **Available RAM:** $R_{\text{RAM}}^{i} \le C_{\text{RAM}}^{k,\text{avail}}$
  * **Concurrency limit:** $N_{k}^{\text{active}} + 1 \le N_{k}^{\text{max}}$

  Only when all three conditions hold is the task dispatched to VM $k$; otherwise, it remains queued in the server.

* **CPU sharing & power:** Concurrent tasks on a VM share compute capacity either weighted by CPU demand or using an equal fair-share approach. Server power consumption follows:

  $$
  P = P_{\text{static}} + \alpha u^{\beta}
  $$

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

For further updates, you can check out the [`post-audit-changes`](https://github.com/abdellatifzakira/simple-python-cloud-simulator/tree/post-audit-changes) branch. It contains corrections and results from conducted experiments on heuristic and RL-based schedulers.