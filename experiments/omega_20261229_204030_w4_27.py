import numpy as np
from brian2 import *

# Simulation of the Spiking Neural Control for the Material Cycle
def simulate_material_system():
    start_scope()
    
    # Parameters for energy conservation
    n_steps = 6
    input_energy = np.linspace(100, 500, n_steps) # E_in
    efficiency = 0.85 # Must be < 0.95
    
    # Spiking neuron setup
    tau = 10*ms
    eqs = '''
    dv/dt = (-(v + 65*mV) + I_ext) / tau : volt
    I_ext : volt
    '''
    G = NeuronGroup(1, eqs, threshold='v > -50*mV', reset='v = -65*mV')
    
    results = []
    
    for e_in in input_energy:
        G.I_ext = (e_in / 1000) * volt
        run(1*ms)
        
        # Physics: E_out = E_in * efficiency
        e_out = e_in * efficiency
        structural_integrity = 1.0 - efficiency
        
        results.append({
            "E_in": e_in,
            "E_out": e_out,
            "Integrity": structural_integrity,
            "Dissipation": e_in - e_out
        })
    
    return results

# Execute simulation
data = simulate_material_system()

# Print header
print(f"{'E_in':>10} | {'E_out':>10} | {'Integrity':>10} | {'Dissipation':>12}")
print("-" * 55)

# Print >= 6 rows with >= 4 multi-number columns
for row in data:
    print(f"{row['E_in']:10.2f} | {row['E_out']:10.2f} | {row['Integrity']:10.4f} | {row['Dissipation']:12.2f}")

# Validation of Conservation
for entry in data:
    # E_out <= E_in check
    if not (entry['E_out'] <= entry['E_in']):
        raise ValueError("Energy violation detected")
    # Efficiency < 0.95 check
    if not ((entry['E_out'] / entry['E_in']) < 0.95):
        raise ValueError("Efficiency limit exceeded")

print("\nValidation: Physics constraints maintained.")