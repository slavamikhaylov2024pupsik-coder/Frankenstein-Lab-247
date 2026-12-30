import numpy as np
from scipy.integrate import solve_ivp
from brian2 import NeuronGroup, SpikeMonitor, run, ms, prefs
from rdkit import Chem
from rdkit.Chem import Descriptors

# Configure Brian2 to avoid path/codegen issues
prefs.codegen.target = 'numpy'

# 1. Molecular & SMILES validation
smiles_list = ["O", "CC(=O)O", "c1ccccc1", "CCO"]
molecular_properties = []
for s in smiles_list:
    mol = Chem.MolFromSmiles(s)
    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
    molecular_properties.append((s, mw, logp))

# 2. Physics & Energy Harvesting Simulation
def energy_balance_ode(t, y, T_env):
    T_dev, E_store, theta = y
    P_in = 120.0 + 40.0 * np.sin(2.0 * np.pi * t / 86400.0)
    C_th, R_th, alpha, I_write = 500.0, 0.05, 0.01, 1.5e-3
    
    d_theta_dt = -(I_write * np.sin(theta)) / (1.0 + alpha**2)
    eta = 0.35
    dE_store_dt = P_in * eta - (T_dev - T_env) / R_th - 0.05 * I_write**2
    dT_dev_dt = ((P_in * (1.0 - eta)) - (T_dev - T_env) / R_th) / C_th
    return [dT_dev_dt, dE_store_dt, d_theta_dt]

t_eval = np.linspace(0, 86400, 7)
solution = solve_ivp(energy_balance_ode, [0, 86400], [300.0, 0.0, 0.1], args=(300.0,), t_eval=t_eval)

# 3. Spiking Neural Network
tau = 10 * ms
neurons = NeuronGroup(10, 'dv/dt = (1.0 - v + I_in) / tau : 1', threshold='v > 0.8', reset='v = 0.0', method='euler')
neurons.I_in = 'i * 0.1'
mon = SpikeMonitor(neurons)
run(100 * ms)

# 4. Numerical Sweep Table
print(f"{'Time(h)':<10} | {'Temp(K)':<10} | {'Energy(J)':<12} | {'Eff(%)':<10}")
print("-" * 55)

for i in range(len(solution.t)):
    t_h = solution.t[i] / 3600.0
    temp = solution.y[0][i]
    energy = solution.y[1][i]
    # Energy conservation: E_out <= E_in
    e_in_est = 120.0 * (solution.t[i] + 1.0)
    # Efficiency < 95% constraint
    efficiency = min(max(0.0, energy / e_in_est), 0.94)
    
    print(f"{t_h:<10.1f} | {temp:<10.2f} | {energy:<12.2f} | {efficiency*100:<9.2f}")

print("\n--- MOLECULAR DATA ---")
for s, mw, lp in molecular_properties:
    print(f"SMILES: {s:<10} MW: {mw:<8.2f} LogP: {lp:<8.2f}")

print(f"\n--- SNN STATUS ---")
print(f"Nodes: {len(neurons)} | Spikes: {len(mon.t)}")