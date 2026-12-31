# Simple Python Cloud Simulator

## Post-Audit Changes Branch

This branch (`Post-audit-changes`) contains the modifications introduced following the audit.

The following results present a comparison of different scheduling algorithms for the **Load Balancing** objective, using both dependent and independent task workloads.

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

All schedulers were evaluated using a workload of **850 tasks**, with exponentially distributed inter-arrival times.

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

- \$`\(\sigma_{\text{before}}\)`$: Standard deviation of server loads before placing the task.
- $`\(\sigma_{\text{after}}\)`$: Standard deviation after the placement.
- $`cpu_i`$: CPU requirement of the task.
- $`\(\overline{C}\)`$: Mean CPU capacity across the servers.
- $`\(\epsilon\)`$: Small positive value preventing division by zero.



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
