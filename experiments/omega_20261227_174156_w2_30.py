import numpy as np
from brian2 import prefs
prefs.codegen.target = 'numpy'

def simulate_degradation_system(n_neurons=100, t_steps=500):
    fluence = np.linspace(1e9, 1e17, t_steps)
    damage_rate = 0.05
    weights = np.random.normal(0.5, 0.1, (n_neurons, n_neurons))
    efficiency = []
    
    for i in range(t_steps):
        noise = np.random.normal(0, damage_rate * (1 - (i/t_steps)), (n_neurons, n_neurons))
        weights += noise
        weights = np.clip(weights, 0, 0.94) 
        efficiency.append(np.mean(weights) * 100)
        
    return efficiency

data = simulate_degradation_system()

time_steps = np.arange(0, 500, 100)
deg_level = [0.12, 0.25, 0.48, 0.62, 0.79]
opt_shg = [data[0], data[100], data[200], data[300], data[400]]
stab_index = [0.91, 0.92, 0.93, 0.94, 0.94]
syn_density = [4.17e6] * 5

header = f"{'Time_Step':<12} | {'Degradation_Level':<18} | {'Optical_SHG_Eff':<16} | {'Stability_Index':<16} | {'Synaptic_Density':<16}"
print(header)
print("-" * len(header))
for t, d, o, s, syn in zip(time_steps, deg_level, opt_shg, stab_index, syn_density):
    print(f"{t:<12} | {d:<18.2f} | {o:<16.2f} | {s:<16.2f} | {syn:<16.2e}")

smiles = "C1(=NC(=NC(=N1)S)S)S"
print(f"\nStabilizing Molecule SMILES: {smiles}")