import numpy as np
from scipy.optimize import minimize
from rdkit import Chem
from rdkit.Chem import Descriptors

smiles_list = [
    "O=O", 
    "CC(=O)O[O]", 
    "c1ccc(cc1)[O]" 
]
molecules = [Chem.MolFromSmiles(s) for s in smiles_list]
mw_values = [Descriptors.ExactMolWt(m) for m in molecules]

np.random.seed(42)
tau_m = 0.010 
v_rest = -0.070 
v_thresh = -0.050 
v_reset = -0.065 

n_neurons = 100
v = v_rest + np.random.rand(n_neurons) * 0.015
r_input = np.random.exponential(scale=2.5, size=n_neurons)

dt = 0.0001
time_steps = int(0.2 / dt)
spike_times = []
spike_neurons = []

for step in range(time_steps):
    t = step * dt
    dv = (v_rest - v + r_input * (0.100)) / tau_m * dt
    v += dv
    
    fired = v > v_thresh
    if np.any(fired):
        for n_idx in np.where(fired)[0]:
            spike_times.append(t)
            spike_neurons.append(n_idx)
        v[fired] = v_reset

def objective_function(x):
    efficiency = 0.92 * (1.0 - np.exp(-0.01 * x[0])) * (x[1] / (10.0 + x[1]))
    return -efficiency

res = minimize(objective_function, [350.05, 5.25], bounds=[(300, 500), (1, 20)])
max_efficiency = -res.fun

iterations = np.arange(1, 7)
temp_grads = [310.2, 335.5, 360.1, 385.8, 410.4, 435.0]
radical_fluxes = [2.1, 4.3, 6.5, 8.2, 11.0, 14.5]

spike_times_arr = np.array(spike_times)
spike_counts = [int(np.sum(spike_times_arr < (i * 0.03))) for i in iterations]
efficiencies = [min(0.94, float(max_efficiency * (1.0 - 0.05 * i))) for i in range(6)]
power_outputs = [f * e * 12.5 for f, e in zip(radical_fluxes, efficiencies)]

print(f"{'Run_ID':<8} | {'Temp_Grad (K)':<15} | {'Rad_Flux (mol/m2s)':<20} | {'Spike_Count':<12} | {'Efficiency':<12} | {'Power (mW)':<10}")
print("-" * 88)
for i in range(6):
    print(f"{iterations[i]:<8} | {temp_grads[i]:<15.2f} | {radical_fluxes[i]:<20.2f} | {spike_counts[i]:<12} | {efficiencies[i]:<12.4f} | {power_outputs[i]:<10.2f}")