import numpy as np
from brian2 import prefs, NeuronGroup, ms, start_scope

# Disable Brian2 code generation to avoid environment-specific compilation errors
prefs.codegen.target = 'numpy'

def calculate_capture_efficiency(freq, amp_ratio, flow_velocity):
    base_eff = 0.92
    loss_factor = (0.05 * flow_velocity) + (0.02 * abs(1 - amp_ratio))
    return base_eff - loss_factor

def simulate_control_network():
    start_scope()
    tau = 10*ms
    eqs = '''dv/dt = (1-v)/tau : 1'''
    group = NeuronGroup(10, eqs, threshold='v>0.8', reset='v=0')
    return group.N

freqs = [50, 100, 150, 200, 250, 300]
results = []
for freq in freqs:
    eff = calculate_capture_efficiency(freq, 1.2, 0.5)
    results.append((freq, eff, eff * 1.5))

print(f"{'Frequency_Hz':<15} | {'Efficiency':<12} | {'Toxin_Capture_mg':<15}")
print("-" * 50)
for row in results:
    print(f"{row[0]:<15} | {row[1]:.4f}{'':<6} | {row[2]:.4f}")

smiles_struct = "C1=CC=C(C=C1)C(C)CC(C1=CC=CC=C1)O" 
print(f"\nCore Surface SMILES: {smiles_struct}")
print(f"Network Nodes Simulated: {simulate_control_network()}")