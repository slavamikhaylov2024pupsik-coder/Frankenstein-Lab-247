import numpy as np
import brian2 as b2
from scipy.optimize import minimize

# Simulation of H-SNN: Energy-efficient spiking memory
def simulate_hnm_loop(input_currents):
    # Parameters for energy conservation constraint (Efficiency < 0.95)
    eta = 0.85 
    
    # Physics: Dislocation trap-site density N_T logic mapped to synaptic weight w
    def weight_model(current):
        return 0.5 * np.sqrt(current) 
    
    results = []
    for I in input_currents:
        E_in = I * 1.2
        w = weight_model(I)
        # Energy output scaled by efficiency
        E_out = (I * w) * eta
        results.append((I, w, E_out, E_out <= E_in, E_out/E_in))
    
    return results

# Sweep Table
current_sweep = np.linspace(1.0, 6.0, 6)
data = simulate_hnm_loop(current_sweep)

print(f"{'Input(I)':<10} | {'Weight(w)':<10} | {'E_out':<10} | {'Conserved':<10} | {'Efficiency'}")
print("-" * 65)
for row in data:
    print(f"{row[0]:<10.2f} | {row[1]:<10.3f} | {row[2]:<10.3f} | {str(row[3]):<10} | {row[4]:.2f}")

# Structural constraint validation
assert all(r[4] < 0.95 for r in data), "Efficiency violation detected"
assert all(r[3] is True for r in data), "Energy conservation failure"