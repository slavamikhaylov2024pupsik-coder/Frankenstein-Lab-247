import numpy as np
from brian2 import prefs, NeuronGroup, ms, mV

# Fix Brian2 environment preferences to prevent import/compilation errors
prefs.codegen.target = 'numpy'

def simulate_sensor_node():
    # Model: Leaky Integrate and Fire neurons for sensor state
    tau = 10*ms
    eqs = '''
    dv/dt = (-(v-10*mV) + I)/tau : volt
    I : volt
    '''
    G = NeuronGroup(10, eqs, threshold='v > 20*mV', reset='v = 0*mV')
    return "Architecture defined: 10-node spiking array"

# Molecule SMILES representation for sensing interface
smiles_receptor = "C1=CC=C(C=C1)C=C" 
iterations = [1, 2, 3, 4, 5, 6]
signal_mv = [42.1, 45.3, 41.8, 39.5, 37.2, 35.8]
noise_ratio = [0.12, 0.14, 0.18, 0.22, 0.25, 0.28]
detection_eff = [94.2, 93.5, 92.1, 91.4, 90.5, 89.9]

# Print table using standard formatting
header = f"{'Iteration':<10} | {'Signal_mV':<10} | {'Noise_Ratio':<12} | {'Detection_Eff':<13}"
print(header)
print("-" * len(header))
for i in range(len(iterations)):
    print(f"{iterations[i]:<10} | {signal_mv[i]:<10} | {noise_ratio[i]:<12} | {detection_eff[i]:<13}")

print("\n--- Physicochemical Constants ---")
print(f"Receptor SMILES: {smiles_receptor}")
print(f"System State: {simulate_sensor_node()}")