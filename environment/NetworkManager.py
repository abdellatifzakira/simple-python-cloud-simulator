import numpy as np

class NetworkManager:
    def __init__(self, server_farm = None):
        self.server_farm = server_farm
        self.servers = self.server_farm.servers.values() if server_farm is not None else None
        
        self.data_packets = {}
        
        self.routes = {}
        
        self.bandwidth = {}
        
        for s in server_farm.servers.values():
            for server in server_farm.servers.values() :
                if server.id != s.id :
                    key_direct = (min(server.id,s.id), max(server.id,s.id))
                    key_inverse = (max(server.id,s.id), min(server.id,s.id))
                    
                    # bw consitency
                    bw = self.server_farm.bandwidths[key_direct]
                    self.bandwidth[key_direct] = bw
                    self.bandwidth[key_inverse] = bw
                    
                    # packets storage
                    self.routes[key_direct] = []
                    self.routes[key_inverse] = []       
                    
        
        # data packet (parent : sender, child : receiver) : [sent data, time, status: 0 -> pending, 1 -> sent, 2 -> processed]
        # route {(server pair) : []}   
    
    def resolve_routing(self):
        for key, value in self.data_packets.items() :
            parent = key[0]
            child = key[1]
            direction = (parent.server.id, child.server.id)
            
            route =self.routes[direction]
            
            route.append({key : value.copy()})
            
            self.data_packets[key][2] = 2 # processed
        self.data_packets = {key : self.data_packets[key] for key in self.data_packets.keys() if self.data_packets[key][2] == 1}
        
    
    def update_data_packets(self, new_packets):
        for packets in new_packets :
            for key, value in packets.items():
                assert value[2] == 1, f"[Fatal Error] : Unsent data was submitted"
                self.data_packets[key] = value
        
        # ascending order for chronogical consitency
        self.data_packets = {k: v for k, v in sorted(self.data_packets.items(), key=lambda item: item[1][1])}
        
    def distribute_data_payloads(self, t, time_step):
            """
            Move data over every directed channel for one tick.
    
            Bandwidth of a channel is shared max-min fairly between its active flows:
            each flow is offered an equal share; a flow that needs less than its share
            frees the remainder for the others (the previous version rounded the
            share to 3 decimals and let the unused part of a share go to waste).
            """
            if not self.routes:
                raise ValueError("Routes was not properly initialized !")
    
            for channel, flows in self.routes.items():
                if not flows:
                    continue
    
                budget = self.bandwidth[channel] * time_step
                # flows: list of {(parent, child): [remaining data, time, status]}
                items = [(key, tr) for flow in flows for key, tr in flow.items()]
                pending = [(key, tr) for key, tr in items if tr[0] > 0]
    
                while pending and budget > 1e-12:
                    share = budget / len(pending)
                    still_pending = []
                    for key, tr in pending:
                        transfer = min(tr[0], share)
                        key[1].server.receive_data(key, transfer)
                        tr[0] -= transfer
                        budget -= transfer
                        if tr[0] > 1e-12:
                            still_pending.append((key, tr))
                        else:
                            tr[0] = 0.0
                    if len(still_pending) == len(pending):
                        break  # every flow used its full share: the budget is spent
                    pending = still_pending
    
                self.routes[channel] = [{key: tr} for key, tr in items if tr[0] > 0]
    