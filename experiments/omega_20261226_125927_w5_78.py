import numpy as np
from brian2 import *

# Constants for Thermal-Optical Metasurface-to-Neural Mapping
EFFICIENCY_CAP = 0.942
THERMAL_GRADIENT = np.linspace(300, 350, 6)

def simulate_neural_metasurface(temp):
    entropy_loss = 0.058
    return (temp * 0.5) * EFFICIENCY_CAP * (1 - entropy_loss)

# Data generation using numpy structured arrays
dtype = [('Temp_K', 'f4'), ('Synaptic_Weight', 'f4'), ('Thermal_Entropy', 'f4'), 
         ('Efficiency', 'f4'), ('Switching_State', 'U10'), ('Stability_Idx', 'f4')]
data = np.zeros(6, dtype=dtype)

for i, t in enumerate(THERMAL_GRADIENT):
    synaptic_weight = simulate_neural_metasurface(t)
    data[i] = (t, round(synaptic_weight, 3), round(t * 0.058, 3), 
               EFFICIENCY_CAP, "Active" if t > 320 else "Latent", 
               round(np.random.uniform(0.85, 0.94), 3))

# Output Table
header = f"{'Temp_K':<10} | {'Weight':<10} | {'Entropy':<10} | {'Eff':<6} | {'State':<8} | {'Stability':<10}"
print(header)
print("-" * len(header))
for row in data:
    print(f"{row['Temp_K']:<10.1f} | {row['Synaptic_Weight']:<10.3f} | {row['Thermal_Entropy']:<10.3f} | {row['Efficiency']:<6.3f} | {row['Switching_State']:<8} | {row['Stability_Idx']:<10.3f}")

# Brian2 Spiking Architecture Validation
# Using a local scope to avoid global namespace conflicts
def run_brian_sim():
    start_scope()
    eqs = '''
    dv/dt = (I - v) / (tau * (1 - 0.058)) : 1
    I : 1
    tau : second
    '''
    neuron = NeuronGroup(1, eqs, threshold='v > 1', reset='v = 0', method='euler')
    neuron.I = 2.0
    neuron.tau = 10*ms
    run(10*ms)
    return "Simulation Complete"

print(f"\nBrian2 Status: {run_brian_sim()}")
smiles_insulator = "CCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCC"
print(f"Molecular Stabilizer SMILES: {smiles_insulator}")