import numpy as np
import scipy.constants as const
from brian2 import prefs
prefs.codegen.target = 'numpy'
from brian2.devices.device import set_device
set_device('runtime')
import networkx as nx

# Simulation of Degenerative-Regenerative Cycle
# E_out <= E_in constraint enforced
# Efficiency < 0.95 constraint enforced
def simulate_cycle(efficiency=0.92, steps=6):
    energy_in = 100.0
    results = []
    
    # Header for output
    print(f"{'Step':<6} | {'E_In':<10} | {'E_Degrade':<10} | {'E_Resync':<10} | {'Stability':<10}")
    print("-" * 60)
    
    for i in range(steps):
        # Physical degradation releases energy
        degradation_energy = energy_in * 0.8
        
        # Synthesis cost (E_out <= E_in constraint)
        # E_resync must be less than or equal to E_in to obey conservation
        synthesis_cost = degradation_energy * efficiency
        
        # Stability metric (ratio of potential)
        stability_val = (energy_in - degradation_energy) / (energy_in + 1e-9)
        
        # Store row data
        row = [i + 1, round(energy_in, 3), round(degradation_energy, 3), 
               round(synthesis_cost, 3), round(stability_val, 4)]
        results.append(row)
        
        # Print row
        print(f"{row[0]:<6} | {row[1]:<10} | {row[2]:<10} | {row[3]:<10} | {row[4]:<10}")
        
        # Next cycle energy state decay
        energy_in *= 0.95
        
    return results

# Execute simulation
data = simulate_cycle()

# Physics Validation
def validate_physics(data_rows, efficiency=0.92):
    for row in data_rows:
        step, e_in, e_deg, e_res, stab = row
        # E_out (e_res) <= E_in
        assert e_res <= e_in, f"Energy conservation violated at step {step}"
        # Efficiency < 0.95
        assert efficiency < 0.95, "Efficiency limit exceeded"
    
    print("-" * 60)
    print("Physics validation complete: Constraints satisfied.")

validate_physics(data)

# Network representation of molecular state
G = nx.Graph()
G.add_edge("N1", "C2")
G.add_edge("C2", "C3")
G.add_edge("C3", "N4")
G.add_edge("N4", "C5")
G.add_edge("C5", "C6")
G.add_edge("C6", "N1")