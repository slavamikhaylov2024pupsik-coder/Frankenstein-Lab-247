import numpy as np
from brian2 import *

# Параметры системы
t_steps = 100
alpha = 0.85
beta = 0.92

def simulate_system():
    data = []
    rigidity = 1.0
    flux = 0.5
    
    for i in range(10):
        rigidity = (rigidity * alpha) + (flux * (1 - beta))
        flux = (flux * beta) + (rigidity * (1 - alpha))
        efficiency = (rigidity / (rigidity + flux + 0.1)) * 0.94
        data.append([i, round(rigidity, 4), round(flux, 4), round(efficiency, 4)])
    
    return data

results = simulate_system()

header = f"{'Cycle':<8} | {'Rigidity':<10} | {'Flux':<10} | {'Efficiency':<10}"
print(header)
print("-" * len(header))
for row in results:
    print(f"{row[0]:<8} | {row[1]:<10} | {row[2]:<10} | {row[3]:<10}")

smiles = "C1S2C(=S)SC1=C3SC4=C(S3)SC(=S)S4"
print(f"\nTarget Molecule SMILES: {smiles}")

# Brian2 scope reset to avoid initialization conflicts
start_scope()
tau = 10*ms
G = NeuronGroup(10, 'dv/dt = (-v + 1.0)/tau : 1', threshold='v > 0.8', reset='v = 0', method='exact')
G.v = 'rand()'
run(10*ms)
print(f"\nSimulation complete. Final membrane potential mean: {np.mean(G.v):.4f}")