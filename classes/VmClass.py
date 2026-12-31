from collections import deque

class Vm:
    def __init__(self, id: int, c_cpu: float, c_ram: float, compute_power: float):

        self.id = id

        self.cpu = c_cpu
        self.ram = c_ram
        self.compute_power = compute_power


        self.server = None

        self.hosted_task = {}
        self.pending_tasks = deque()

        self.used_cpu = 0.0
        self.used_ram = 0.0
        
        self.max_concurrent_tasks = 100
        self.completed_tasks = 0
        
        self.max_concurrent_tasks_count = 0
        

    # ----------------------------
    # RESOURCE CHECK
    # ----------------------------
    def check_req_constraint(self, task):
        return (
            self.used_cpu + task.cpu <= self.cpu and
            self.used_ram + task.ram <= self.ram and
            len(self.hosted_task) + 1 <= self.max_concurrent_tasks
        )
        

        


    # ----------------------------
    # HOST TASK
    # ----------------------------
    def host_task(self, task):     
        
        self.hosted_task[task] = task.job_id

        self.used_cpu += task.cpu
        self.used_ram += task.ram
        
        task.status = 2  # running
        
        return True
    
    
    def time_step_tasks(self, _t, time_step):
        """
        Advance every hosted task over the interval (_t - time_step, _t].

        Execution model (unchanged in spirit, now exact inside a tick):
        the VM delivers `compute_power` instructions/second, split equally
        between the tasks it hosts (egalitarian processor sharing). `task.cpu`
        is an admission reservation only; it does not change execution speed.

        The previous implementation advanced all tasks by a fixed
        `dt*compute_power/n` and detected completion only at tick boundaries,
        which (a) always rounded finish times UP to the next tick and (b) wasted
        the capacity left over in a task's last tick. Here the tick is processed
        as a sequence of completion events, so a task alone on a VM finishes at
        exactly instructions/compute_power regardless of `time_step`, and
        `task.end_time` is the exact (sub-tick) finish time.
        """
        if not self.hosted_task:
            return

        n_hosted = len(self.hosted_task)
        if n_hosted > self.max_concurrent_tasks_count:
            self.max_concurrent_tasks_count = n_hosted

        mu = self.compute_power
        t_start = _t - time_step
        elapsed = 0.0
        tasks = list(self.hosted_task.keys())

        # An epsilon of 1e-6 instructions (~1e-15 s) absorbs float round-off.
        eps = 1e-6
        while tasks and elapsed < time_step:
            k = len(tasks)
            r_min = min(t.remaining_instructions for t in tasks)
            time_to_next = (r_min * k / mu) if r_min > eps else 0.0
            left = time_step - elapsed

            if time_to_next <= left + 1e-12:
                # at least one task completes inside this tick
                for t in tasks:
                    t.remaining_instructions -= r_min
                elapsed = min(time_step, elapsed + time_to_next)
                finish_time = t_start + elapsed
                survivors = []
                for t in tasks:
                    if t.remaining_instructions <= eps:
                        t.remaining_instructions = 0.0
                        t.completion_time += elapsed
                        self.release_task(t, finish_time)
                    else:
                        survivors.append(t)
                tasks = survivors
            else:
                # nobody completes before the end of the tick
                share = left * mu / k
                for t in tasks:
                    t.remaining_instructions -= share
                elapsed = time_step
                break

        # survivors ran for the whole tick
        for t in tasks:
            t.completion_time += time_step

    # ----------------------------
    # FINISH TASK
    # ----------------------------
    def release_task(self,task, t):
        if task not in self.hosted_task:
            return False

        self.used_cpu -= task.cpu
        self.used_ram -= task.ram
        
        task.on_finished(t) # Inter-tasks notification 
        task.end_time = t
        task.status = 0

        if (self.server is not None) and self.server.network_enabled:
            self.server.save_data(task, t)
        
        self.hosted_task.pop(task)
        if self.server is not None:
            self.server.hosted_tasks.pop(task)
        self.completed_tasks += 1

        return True
    
    
    
    
    
    
    def print_details(self):
        print("CPU : ", self.cpu)
        print("RAM : ", self.ram)
        print("USED CPU : ", self.used_cpu)
        print("USED RAM : ", self.used_ram)


if __name__ == "__main__" :
    from TaskClass import Task
    
    print("="*50)
    print("SINGLE TASK EXECUTION TEST :")
    print("="*50)
    
    task = Task(id=0, job_id=0,
                     cpu = 10, ram = 10,
                     status=1, num_instructions= 1e5,
                     size = 10)
    dt = 0.01
    ndigits = 6
    vm = Vm(
        id = 0,
        c_cpu=20,
        c_ram=20,
        compute_power= 1e6
    )
    t = 0
    if vm.check_req_constraint(task= task):
        vm.host_task(task=task)
        task.vm = vm
        task.start_time = t
        print("TASK HOSTED SUCCESSFULLY")
    print(f"TASK STATUS : {task.status}")
    
    while task.remaining_instructions > 0:
        t += dt
        vm.time_step_tasks(_t=t, time_step=dt)
    print("TASK FINISHED")
    print(f"TASK STATUS : {task.status}")
    print("EXPECTED EXECUTION TIME : 0.1s")
    print("MEASURED EXECUTION TIME : ", round(t, ndigits=ndigits), f"s | ROUNDED TO THE {ndigits}TH DIGIT")  
    print("TASK EXECUTION TIME : ", round(task.end_time - task.start_time, ndigits=ndigits), f"s | ROUNDED TO THE {ndigits}TH DIGIT")  
    
    
    print("="*50)
    print("CONCURRENT TASKS EXECUTION TEST :")  
    print("="*50)
    
    task_1 = Task(id=0, job_id=0,
                     cpu = 10, ram = 10,
                     status=1, num_instructions= 1e5,
                     size = 10)
    
    task_2 = Task(id=0, job_id=0,
                         cpu = 10, ram = 10,
                         status=1, num_instructions= 1e5,
                         size = 10)
    
    vm_concurrent = Vm(
                        id = 0,
                        c_cpu=20,
                        c_ram=20,
                        compute_power= 1e6
                    )
    t = 0
    if vm_concurrent.check_req_constraint(task_1):
        vm_concurrent.host_task(task_1)
        task_1.vm = vm_concurrent
        task_1.start_time = t
        print("HOSTING THE FIRST TASK")
    if vm_concurrent.check_req_constraint(task_2):
            vm_concurrent.host_task(task_2)
            task_2.vm = vm_concurrent
            task_2.start_time = t
            print("HOSTING THE SECOND TASK")
        
    
    
    while vm_concurrent.hosted_task :
        t += dt
        vm_concurrent.time_step_tasks(_t = t, time_step= dt)
        
    
    
    print("EXPECTED EXECUTION TIME : 0.2s")
    print("MEASURED EXECUTION TIME : ", round(t, ndigits=ndigits), f"s | ROUNDED TO THE {ndigits}TH DIGIT")  
    print("EXPECTE EXECUTION PER TASK : 0.2s")
    print("MEASURED EXECUTION TIME PER TASK : ", round(task_1.end_time - task_1.start_time, ndigits=ndigits), f"s | ROUNDED TO THE {ndigits}TH DIGIT") 
    print("MEASURED EXECUTION TIME PER TASK : ", round(task_2.end_time - task_2.start_time, ndigits=ndigits), f"s | ROUNDED TO THE {ndigits}TH DIGIT") 
    
    
    