import numpy as np
from templates.Scheduler import Scheduler

class RoundRobinScheduler(Scheduler):
    def __init__(self, mode="BENCHMARK"):
        super().__init__("RR", 'Round Robin')
        self.pointer = 0
        self.mode = mode
        
    
    def assign_tasks(self, ready_tasks, t):
             n = len(self.servers)
             for task in ready_tasks :
                 assert all(parent.status == 0 for parent in task.parents),(
                         f"DAG violation: Task {task.id} scheduled "
                         "before all parents finished"
                     )
     
                 if self.mode == "CHECK":
                     # legacy behaviour, kept for the consistency tests:
                     # one attempt per task, the pointer always advances.
                     server = self.servers[self.pointer]
                     if server.first_check(task):
                         server.add_task_to_queue(task, t)
                     self.pointer = (self.pointer + 1) % n
                     continue
     
                 # BENCHMARK: strict rotation, skipping servers that can never host the
                 # task. (first_check is a static capacity test, so retrying the same
                 # server on the next tick could never succeed -> the old code stalled.)
                 for offset in range(n):
                     index = (self.pointer + offset) % n
                     server = self.servers[index]
                     if server.first_check(task):
                         server.add_task_to_queue(task, t)
                         self.pointer = (index + 1) % n
                         break
                 else:
                     raise ValueError(
                         f"Task {task.id} of job {task.job_id} does not fit on any server"
                     )
     