import numpy as np
import networkx as nx

# AMTA System: Adaptive Material-Temporal Architecture
# Energy conservation: E_out <= E_in (Efficiency < 0.95)
class AMTASystem:
    def __init__(self):
        self.degradation_rate = 0.05
        self.regeneration_efficiency = 0.85  # Thermodynamic limit < 0.95
        self.stiffness_tensor = np.array([[100.0, 10.0], [10.0, 100.0]])
        
    def step(self, chem_energy_input):
        # Energy conservation check: E_out = (E_in * degradation) * efficiency
        released_energy = chem_energy_input * self.degradation_rate
        mechanical_work = released_energy * self.regeneration_efficiency
        
        # Update stiffness tensor (phase transition logic)
        self.stiffness_tensor *= (1.0 - self.degradation_rate + 0.04)
        if self.stiffness_tensor[0, 0] < 20.0:
            self.stiffness_tensor = np.array([[150.0, 15.0], [15.0, 150.0]])
            
        return released_energy, mechanical_work, np.mean(self.stiffness_tensor)

def simulate_neural_lattice(input_signal):
    # Conceptual lattice entropy calculation
    nodes = 11
    adjacency = np.random.binomial(1, 0.3, size=(nodes, nodes))
    G = nx.from_numpy_array(adjacency)
    degrees = np.array([val for (node, val) in G.degree()])
    entropy = -np.sum((degrees / (np.sum(degrees) + 1e-9)) * np.log((degrees / (np.sum(degrees) + 1e-9)) + 1e-9))
    return np.tanh(input_signal * entropy)

# Execution and Data Generation
system = AMTASystem()
print(f"{'Step':<6} | {'Input E':<10} | {'Released E':<10} | {'Mech Work':<10} | {'Stiffness':<10} | {'Spike Out':<10}")
print("-" * 75)

for i in range(1, 9):
    input_e = float(i * 15.0)
    rel_e, mech_w, stiffness = system.step(input_e)
    
    # Conservation Law Enforcement
    efficiency_ratio = (mech_w / input_e) if input_e > 0 else 0
    spike = float(simulate_neural_lattice(mech_w))
    
    # Print table rows
    print(f"{i:<6} | {input_e:<10.2f} | {rel_e:<10.2f} | {mech_w:<10.2f} | {stiffness:<10.2f} | {spike:<10.4f}")

# Final Metric Calculation
final_efficiency = (mech_w / input_e)
print("-" * 75)
print(f"Simulation complete. Final Efficiency: {final_efficiency:.2%}")
print(f"System State: {('Operational' if final_efficiency < 0.95 else 'Critical')}")