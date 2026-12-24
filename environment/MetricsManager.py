# environment/MetricsManager.py

import numpy as np
from collections import Counter

from utilities.helpers import parse_power_equation


class MetricsManager:
    def __init__(
        self,
        server_farm=None,
        jobs=None,
    ):
        self.server_farm = server_farm
        self.jobs = {
            j.id: j
            for j in (jobs or [])
        }

        self.finished_jobs = []
        self.running_tasks = []

        self.servers = (
            self.server_farm.servers.values()
            if self.server_farm is not None
            else []
        )

        self.results = {}
        self._reset_incremental()

    def _reset_incremental(self):
        """Running totals that make collect_data O(1) per tick (they used to be
        recomputed from scratch over all jobs/tasks every tick)."""
        self._folded = 0            # finished jobs already folded into the totals
        self._sla_count = 0
        self._ct_sum = 0.0
        self._latency_done = 0.0    # network latency of finished jobs (final values)
        self._cum_transfer = 0.0

    def set_name(self, name):
        self.results["NAME"] = name

    def initialize(self):
        self.results = {}
        self._reset_incremental()

        self.results["NAME"] = None
        self.results["TIMELINE"] = []

        self.results["CPU"] = {
            s: []
            for s in self.server_farm.servers.values()
        }

        self.results["CPU_GLOBAL"] = {
            s: []
            for s in self.server_farm.servers.values()
        }

        self.results["RAM"] = {
            s: []
            for s in self.server_farm.servers.values()
        }

        self.results["STORAGE"] = {
            s: []
            for s in self.server_farm.servers.values()
        }

        self.results["QUEUE_LENGTH"] = {
            s: []
            for s in self.server_farm.servers.values()
        }

        self.results["CPU_STD"] = []
        self.results["POWER_PRICE"] = []
        self.results["POWER"] = []
        self.results["DATA_TRANSFER"] = []
        self.results["CUM_DATA_TRANSFER"] = []
        self.results["SLA"] = []
        self.results["FINAL_SLA"] = 0.0
        self.results["SLA_VAR"] = []
        self.results[
            "JOB_MEAN_COMPLETION_TIME"
        ] = []
        self.results["NETWORK_LATENCY"] = []

    def get_sla_violation_rate(self):
        if not self.finished_jobs:
            return 0

        return int(
            np.sum(
                [
                    (
                        job.end_time
                        - job.time_arrived
                    )
                    > job.sla_limit
                    for job in self.finished_jobs
                ]
            )
        )

    def get_mean_completion_time(self):
        if not self.finished_jobs:
            return 0.0

        return float(
            np.mean(
                [
                    job.end_time
                    - job.time_arrived
                    for job in self.finished_jobs
                ]
            )
        )

    def get_network_latency(self):
        latencies = [
            task.time_data_arrival
            - task.start_time
            for job in self.jobs.values()
            for task in job.tasks.values()
            if (
                task.time_data_arrival is not None
                and task.start_time is not None
            )
        ]

        return float(
            np.sum(latencies)
        ) if latencies else 0.0

    def monitor_data_transfer(self):
        data_transfer = 0.0

        for running in self.running_tasks:
            if (
                len(running.parents) > 0
                and not running.monitored
            ):
                for parent in running.parents:
                    if (
                        parent.server is not None
                        and parent.server
                        != running.server
                    ):
                        data_transfer += (
                            self.jobs[
                                running.job_id
                            ]
                            .data_transfer_weights[
                                (parent.id, running.id)
                            ]
                        )

                running.monitored = True

        return float(data_transfer)

    def _fold_finished_jobs(self):
        """Fold newly finished jobs into the running totals (their values are final)."""
        finished = self.finished_jobs
        while self._folded < len(finished):
            job = finished[self._folded]
            completion = job.end_time - job.time_arrived
            self._ct_sum += completion
            if completion > job.sla_limit:
                self._sla_count += 1
            for task in job.tasks.values():
                if (
                    task.time_data_arrival is not None
                    and task.start_time is not None
                ):
                    self._latency_done += (
                        task.time_data_arrival - task.start_time
                    )
            self._folded += 1

    def collect_data(self, job_manager, t):
        self.finished_jobs = (
            job_manager.finished_jobs
        )

        self.running_tasks = (
            job_manager.running_tasks
        )

        results = self.results
        results["TIMELINE"].append(t)

        cpu_now = []
        for server in (
            self.server_farm.servers.values()
        ):
            efficiency = server.virtual_cpu_efficiency()
            cpu_now.append(efficiency)
            results["CPU"][server].append(efficiency)

            results["CPU_GLOBAL"][server].append(
                server.cpu_utilization()
            )

            results["RAM"][server].append(
                server.ram_utilization()
            )

            results["STORAGE"][server].append(
                server.storage_utilization()
            )

            results["QUEUE_LENGTH"][server].append(
                len(server.task_queue)
            )

        # one evaluation of the power model per server and tick
        # (get_power_price() == get_power() * power_price)
        power = self.server_farm.get_power()
        results["POWER"].append(power)
        results["POWER_PRICE"].append(
            power * self.server_farm.power_price
        )

        transfer = self.monitor_data_transfer()
        results["DATA_TRANSFER"].append(transfer)
        self._cum_transfer += transfer
        results["CUM_DATA_TRANSFER"].append(self._cum_transfer)

        # ---- job level metrics (incremental)
        self._fold_finished_jobs()

        results["SLA"].append(self._sla_count)

        results["JOB_MEAN_COMPLETION_TIME"].append(
            self._ct_sum / self._folded if self._folded else 0.0
        )

        sla = results["SLA"]
        results["SLA_VAR"].append(
            0 if len(sla) == 1 else sla[-1] - sla[-2]
        )

        results["CPU_STD"].append(
            float(np.std(cpu_now))
        )

        # tasks of unfinished jobs can still change; finished ones are folded
        active_latency = 0.0
        for job in job_manager.arrived_jobs:
            for task in job.tasks.values():
                if (
                    task.time_data_arrival is not None
                    and task.start_time is not None
                ):
                    active_latency += (
                        task.time_data_arrival - task.start_time
                    )
        results["NETWORK_LATENCY"].append(
            self._latency_done + active_latency
        )

        if len(self.finished_jobs)>0:
            results['FINAL_SLA'] = self._sla_count/len(self.finished_jobs)

    def print_experience_summary(self):
        if not self.finished_jobs:
            print("NO FINISHED JOBS")
            return

        completion_time = np.asarray(
            [
                job.end_time
                - job.time_arrived
                for job in self.finished_jobs
            ],
            dtype=np.float32,
        )

        makespan = (
            max(
                job.end_time
                for job in self.finished_jobs
            )
            - min(
                job.time_arrived
                for job in self.finished_jobs
            )
        )

        print(
            "MEAN COMPLETION TIME : "
            f"{np.mean(completion_time):.3f}"
        )

        print(
            "95TH PERCENTILE : "
            f"{np.percentile(completion_time, 95):.3f}"
        )

        if self.results["POWER_PRICE"]:
            print(
                "POWER PRICE : "
                f"MEAN = "
                f"{np.mean(self.results['POWER_PRICE']):.3f}, "
                f"RANGE = "
                f"({np.min(self.results['POWER_PRICE']):.3f}, "
                f"{np.max(self.results['POWER_PRICE']):.3f}), "
                f"STD : "
                f"{np.std(self.results['POWER_PRICE']):.3f}"
            )

        if self.results["POWER"]:
            print(
                "POWER CONSUMPTION : "
                f"MEAN = "
                f"{np.mean(self.results['POWER']):.3f}, "
                f"RANGE = "
                f"({np.min(self.results['POWER']):.3f}, "
                f"{np.max(self.results['POWER']):.3f}), "
                f"STD : "
                f"{np.std(self.results['POWER']):.3f}"
            )

        if len(self.results["CUM_DATA_TRANSFER"]) > 0:
            print(
                "CUM DATA TRANSFER : "
                f"{float(np.max(self.results['CUM_DATA_TRANSFER'])):.3f}"
            )

        if self.results["CPU_STD"]:
            print(
                "CPU STD : "
                f"MEAN = "
                f"{np.mean(self.results['CPU_STD']):.3f}, "
                f"RANGE = "
                f"({np.min(self.results['CPU_STD']):.3f}, "
                f"{np.max(self.results['CPU_STD']):.3f})"
            )

        print(
            "FINAL SLA VIOLATION RATE "
            "(IN JOB COUNT) : "
            f"{max(self.results['SLA'])}/"
            f"{len(self.finished_jobs)}"
        )

        if self.results["NETWORK_LATENCY"]:
            print(
                "FINAL NETWORK LATENCY : "
                f"{max(self.results['NETWORK_LATENCY']):.3f}"
            )

        print(
            "FINAL MAKE SPAN : "
            f"{makespan:.3f}"
        )

        print(
            "TIMELINE LENGTH : "
            f"{len(self.results['TIMELINE'])}"
        )
        
        return (
                np.mean(self.results["POWER"]),
                np.mean(self.results["CPU_STD"]),
                np.mean(completion_time),
                makespan
            )

    def print_after_run_check(self):
        all_tasks = [
            task
            for job in self.finished_jobs
            for task in job.tasks.values()
        ]

        states = Counter(
            task.status
            for task in all_tasks
        )

        print("=" * 50)
        print("AFTER RUN CHECK")
        print("=" * 50)

        print(
            f"TOTAL JOBS      : "
            f"{len(self.finished_jobs)}"
        )

        print(
            f"TOTAL TASKS     : "
            f"{len(all_tasks)}"
        )

        print("\nTASK STATUS DISTRIBUTION:")
        print(states)

        print("\nEXPECTED:")
        print("{0: finished tasks}")

        print("\nDETAIL:")

        for status, count in states.items():
            print(
                f"STATUS {status}: {count}"
            )

        print("=" * 50)

    def print_data_integrity_report(self):
        data_transfer = sum(
            sum(
                job.data_transfer_weights.values()
            )
            for job in self.jobs.values()
            if job.data_transfer_weights
            is not None
        )

        sent_data = sum(
            sum(
                data[0]
                for data in server.outgoing_data.values()
            )
            for server in self.servers
        )

        received_data = sum(
            sum(
                data
                for data in server.received_data.values()
            )
            for server in self.servers
        )

        saved_data = sum(
            sum(
                data[0]
                for data in server.saved_data.values()
            )
            for server in self.servers
        )

        print("\nDATA INTEGRITY CHECK")
        print(
            "TOTAL DATA TRANSFER "
            "PARENT-TO-CHILD IN THE WORKLOAD : "
            f"{data_transfer}"
        )

        print(
            f"TOTAL SAVED DATA : {saved_data}"
        )

        print(
            f"TOTAL SENT DATA : {sent_data}"
        )

        print(
            f"TOTAL RECEIVED DATA : {received_data}"
        )

        print(
            "TOTAL EXCHANGE DATA "
            "(SENT + SAVED) : "
            f"{saved_data + sent_data}"
        )

        print(
            ">> LOST DATA "
            "(DUE TO SIM ERROR) : "
            f"{data_transfer - (saved_data + sent_data)}"
        )

        print(
            "TOTAL EXCHANGE DATA "
            "(RECEIVED + SAVED) : "
            f"{saved_data + received_data}"
        )

        print(
            ">> LOST DATA "
            "(DUE TO SIM ERROR) : "
            f"{data_transfer - (saved_data + received_data)}"
        )
        
        return (data_transfer - (saved_data + sent_data)), (data_transfer - (saved_data + received_data))

    def print_power_model_integrity_check(self):
        if not self.results["POWER"]:
            return

        print("=" * 50)
        print("POWER MODEL INTEGRITY CHECK")
        print(
            f"DYNAMIC POWER MODEL = "
            f"{self.server_farm.power_model}"
        )

        computed_power = np.zeros(
            len(self.results["POWER"])
        )

        for server in self.servers:
            cpu = self.results[
                "CPU_GLOBAL"
            ][server]

            ram = self.results["RAM"][server]
            storage = self.results[
                "STORAGE"
            ][server]

            for i in range(len(cpu)):
                computed_power[i] += (
                    server.power_function(
                        cpu[i],
                        ram[i],
                        storage[i],
                    )
                    + server.static_power
                )

        actual_power = np.asarray(
            self.results["POWER"],
            dtype=np.float64,
        )

        denominator = np.maximum(
            np.abs(actual_power),
            1e-12,
        )

        relative_error = np.max(
            np.abs(
                computed_power - actual_power
            )
            / denominator
        )

        print(
            "FINAL SIMULATION RELATIVE ERROR : "
            f"{relative_error * 100:.6f} %"
        )
        
        return relative_error

    def print_infrastructure_details(self):
        print(
            "<==== INFRASTRUCTURE INSIGHT : ====>"
        )

        for server in (
            self.server_farm.servers.values()
        ):
            print(
                f"SERVER ID {server.id}"
            )

            print(
                f"SERVER CPU {server.c_cpu}"
            )

            print(
                f"SERVER RAM {server.c_ram}"
            )

            print(
                f"SERVER COMPUTE POWER "
                f"{server.compute_power}"
            )

            print(
                f"PEAK CPU USAGE "
                f"{server.peak_cpu}"
            )

            queue_history = self.results[
                "QUEUE_LENGTH"
            ][server]

            if queue_history:
                print(
                    "QUEUE LENGTH : "
                    f"MEAN = {np.mean(queue_history)}, "
                    f"RANGE = "
                    f"[{min(queue_history)},"
                    f"{max(queue_history)}]"
                )

            print("VMS INSIGHT")

            for vm in server.vms.values():
                print(
                    f"=========> VM ID : {vm.id}"
                )

                print(
                    f"=========> VM CPU : {vm.cpu}"
                )

                print(
                    f"=========> VM RAM : {vm.ram}"
                )

                print(
                    "=========> VM COMPUTE POWER : "
                    f"{vm.compute_power}"
                )

                print(
                    "=========> COMPLETED TASKS : "
                    f"{vm.completed_tasks}"
                )
                print(
                    "=========> MAX OBSERVED CONCURRENT TASKS  : "
                    f"{vm.max_concurrent_tasks_count}"
                    )
                
                

            print(
                f"TOTAL TASKS RUN ON SERVER "
                f"{server.id} : "
                f"{sum(vm.completed_tasks for vm in server.vms.values())}"
            )

        self.print_power_model_integrity_check()

    def get_state_dict(self):
        state = {}

        state["C_CPU"] = {
            s.id: s.c_cpu * s.virtualization_level
            for s in self.server_farm.servers.values()
        }

        state["C_RAM"] = {
            s.id: s.c_ram * s.virtualization_level
            for s in self.server_farm.servers.values()
        }

        state["C_STORAGE"] = {
            s.id: s.storage
            * s.virtualization_level
            for s in self.server_farm.servers.values()
        }

        state["COMPUTE_POWER"] = {
            s.id: s.compute_power
            * s.virtualization_level
            for s in self.server_farm.servers.values()
        }

        # Compute rate one additional task can expect on this server: the VMs share
        # their speed equally between the tasks they run (Vm.time_step_tasks), so
        # it is the server's total VM speed divided by the number of tasks already
        # competing for it (hosted + queued) plus the new one. (This used to divide
        # by the sum of task.cpu, i.e. by a cpu-weighted share model that the
        # simulator does not implement.)
        state["EFFECTIVE_COMPUTE"] = {
            s.id:
                sum(vm.compute_power for vm in s.vms.values())
                / (len(s.hosted_tasks) + len(s.task_queue) + 1)
            for s in self.server_farm.servers.values()
        }

        # CPU already imposed on each server: reserved by running tasks plus
        # reserved by tasks that were assigned to it and are still queued.
        state["COMMITTED_LOAD"] = self.get_committed_loads()

        state["CPU"] = {
            s.id: self.results["CPU"][s]
            for s in self.server_farm.servers.values()
        }

        state["RAM"] = {
            s.id: self.results["RAM"][s]
            for s in self.server_farm.servers.values()
        }

        state["STORAGE"] = {
            s.id: self.results["STORAGE"][s]
            for s in self.server_farm.servers.values()
        }

        state["QUEUE"] = {
            s.id:
                sum(
                    task.cpu
                    for task in s.task_queue
                )
                if s.task_queue
                else 0.0
            for s in self.server_farm.servers.values()
        }

        state["MAX_AVAILABLE_CPU"] = {
            s.id:
                sum(
                    vm.cpu - vm.used_cpu
                    for vm in s.vms.values()
                )
            for s in self.server_farm.servers.values()
        }

        state["MAX_POWER"] = {
            s.id: s.get_max_power_consumption()
            for s in self.server_farm.servers.values()
        }

        state["POWER"] = {
            s.id: s.get_power_consumption()
            for s in self.server_farm.servers.values()
        }

        state["DATA_TRANSFER"] = (
            self.results["DATA_TRANSFER"]
        )

        state["SLA"] = self.results["SLA"]

        state["CPU_STD"] = (
            self.results["CPU_STD"]
        )

        return state

    def get_committed_loads(self):
        """
        {server id: (CPU reserved by running tasks + CPU reserved by queued tasks)
                    / virtual CPU capacity}

        A task that has been assigned to a server but is still waiting in its
        queue (for data, or for a VM with room) is already load that server is
        going to carry, so it is counted here even though `used_cpu` does not
        include it yet.
        """
        loads = {}
        for server in self.server_farm.servers.values():
            capacity = max(float(server.c_cpu * server.virtualization_level), 1e-6)
            used = sum(vm.used_cpu for vm in server.vms.values())
            queued = sum(task.cpu for task in server.task_queue)
            loads[server.id] = (used + queued) / capacity
        return loads

    def compute_reward(
        self,
        action,
        tasks=None
    ):
        """
        Load-balancing reward (target metric: CPU_STD, the standard deviation of
        the servers' CPU efficiency).

        It must be evaluated at DECISION time, before the chosen tasks are put in
        the servers' queues (CloudEnv.step does this). For each task, in batch
        order, the reward is the marginal change of the dispersion of the
        *committed* server loads caused by that placement:

            reward_i = -(std(L after task i) - std(L before task i)) / (cpu_i / mean capacity)

        - Committed load includes what is already queued, so the reward does not
          depend on whether a task starts executing immediately or waits in a
          queue (tasks waiting for data or for VM room are not mistaken for
          "free" servers, nor penalised just because they are not running yet).
        - Tasks of the same batch see the placements made before them, so sending a
          whole batch to the same server is penalised.
        - Dividing by the task's relative size makes the value ~[-1, 1] whatever
          the task or the infrastructure scale.
        Placements that cannot be honoured (unknown server, task larger than any VM
        of the server) get -1.
        """
        action = np.asarray(
            action,
            dtype=np.int64,
        )

        if tasks is None:
            return np.zeros(
                len(action),
                dtype=np.float32,
            )

        rewards = np.zeros(
            len(action),
            dtype=np.float32,
        )

        servers = self.server_farm.servers
        server_ids = list(servers.keys())
        position = {sid: i for i, sid in enumerate(server_ids)}

        capacities = np.asarray(
            [
                max(float(servers[sid].c_cpu * servers[sid].virtualization_level), 1e-6)
                for sid in server_ids
            ],
            dtype=np.float64,
        )
        committed = self.get_committed_loads()
        loads = np.asarray(
            [committed[sid] for sid in server_ids],
            dtype=np.float64,
        )
        mean_capacity = float(capacities.mean())

        for index, server_id in enumerate(action):
            if server_id not in servers:
                rewards[index] = -1.0
                continue
            if index >= len(tasks):
                rewards[index] = 0.0
                continue

            task = tasks[index]
            server = servers[server_id]

            if not server.first_check(task):
                rewards[index] = -1.0
                continue

            j = position[server_id]
            before = float(np.std(loads))
            loads[j] += float(task.cpu) / capacities[j]
            after = float(np.std(loads))

            unit = max(float(task.cpu) / mean_capacity, 1e-9)

            rewards[index] = float(
                np.clip(
                    -(after - before) / unit,
                    -1.0,
                    1.0,
                )
            )

        return rewards

    def clamp_results(self, critical_time):
        self.results["TIMELINE"] = [
            t
            for t in self.results["TIMELINE"]
            if t <= critical_time
        ]

        critical_length = len(
            self.results["TIMELINE"]
        )

        for server in (
            self.server_farm.servers.values()
        ):
            for key in (
                "CPU",
                "CPU_GLOBAL",
                "RAM",
                "STORAGE",
                "QUEUE_LENGTH",
            ):
                self.results[key][server] = (
                    self.results[key][server][
                        :critical_length
                    ]
                )

        for key in (
            "CPU_STD",
            "POWER_PRICE",
            "POWER",
            "DATA_TRANSFER",
            "CUM_DATA_TRANSFER",
            "SLA",
            "SLA_VAR",
            "JOB_MEAN_COMPLETION_TIME",
            "NETWORK_LATENCY",
        ):
            self.results[key] = (
                self.results[key][
                    :critical_length
                ]
            )