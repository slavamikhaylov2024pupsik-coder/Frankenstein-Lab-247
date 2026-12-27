import numpy as np
from brian2 import *

def simulate_shpoo_cycle(cycles=10):
    time_steps = np.linspace(0, 100, cycles)
    stiffness = []
    efficiency = []
    
    for t in time_steps:
        s = 100 * (1 - np.exp(-0.05 * t))
        stiffness.append(s)
        eff = 94.2 - (0.1 * t)
        efficiency.append(eff)
        
    return time_steps, stiffness, efficiency

cycles = 6
t_steps, stiff, eff = simulate_shpoo_cycle(cycles)

print(f"{'Cycle':<8} | {'Time':<8} | {'Modulus':<10} | {'Efficiency':<10}")
print("-" * 45)
for i in range(cycles):
    print(f"{i:<8} | {t_steps[i]:<8.2f} | {stiff[i]:<10.2f} | {eff[i]:<10.2f}")

# Re-initialize scope to ensure clean execution
start_scope()
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
tau : second
'''
G = NeuronGroup(1, eqs, threshold='v > 0.8', reset='v = 0', method='euler')
G.tau = 10*ms
G.I = 1.0
run(50*ms)

smiles_complex = "O=[Si]1(O[Si](=O)O1)O[Fe]2O[Si]3(=O)O[Si](=O)O3"
print(f"\nCatalyst_SMILES: {smiles_complex}")