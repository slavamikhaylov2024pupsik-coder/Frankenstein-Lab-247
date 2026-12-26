import math

def calculate_piezo_harvest(stress):
    return max(0.0, stress * 0.1)

class MemristiveSkinNode:
    def __init__(self):
        self.conductance = 0.5
        self.dopant_density = 0.05
        
    def apply_sigmoid_transfer(self, x):
        return 1 / (1 + math.exp(-x))
        
    def update_state(self, mechanical_stress, ambient_potential):
        energy_gain = calculate_piezo_harvest(mechanical_stress)
        delta_g = (ambient_potential * self.dopant_density) + energy_gain
        self.conductance = self.apply_sigmoid_transfer(self.conductance + delta_g)
        return self.conductance

def swarm_consensus(nodes):
    if not nodes:
        return 0.0
    collective_field = sum(node.conductance for node in nodes)
    return collective_field / len(nodes)

nodes = [MemristiveSkinNode() for _ in range(3)]
for node in nodes:
    node.update_state(0.8, 0.2)

result = swarm_consensus(nodes)
print(f"Collective Conductance: {result:.4f}")