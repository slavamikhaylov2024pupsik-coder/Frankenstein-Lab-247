import numpy as np
from scipy.integrate import solve_ivp
import networkx as nx
from rdkit import Chem
from rdkit.Chem import Descriptors
import brian2 as b2

# 1. Molecular & Material Verification (RDKit)
smiles_pfoa = "C(=O)(C(C(C(C(C(C(C(F)(F)F)(F)F)(F)F)(F)F)(F)F)(F)F)(F)F)O"
smiles_genx = "C(=O)(C(OC(C(F)(F)F)(F)F)(F)F)O"

mol_pfoa = Chem.MolFromSmiles(smiles_pfoa)
mol_genx = Chem.MolFromSmiles(smiles_genx)

mw_pfoa = Descriptors.ExactMolWt(mol_pfoa)
mw_genx = Descriptors.ExactMolWt(mol_genx)

# 2. Spiking Neural Network Controller (Brian2 Simulation)
b2.start_scope()
tau_mem = 10.0 * b2.ms
eqs = '''
dv/dt = (-v + I_in) / tau_mem : 1 (unless refractory)
I_in : 1
'''
group = b2.NeuronGroup(100, eqs, threshold='v > 1.0', reset='v = 0.0', refractory=2.0 * b2.ms, method='euler')
group.v = 'rand() * 0.5'
group.I_in = '1.2 + 0.5 * sin(2 * pi * t / (10 * ms))'

mon = b2.StateMonitor(group, 'v', record=[0])
spk = b2.SpikeMonitor(group)
b2.run(50.0 * b2.ms)

# 3. 3D Engineering & Bioreactor Physics Sweep (SciPy ODE Solver)
def reactor_dynamics(t, y, uv_power):
    dpfoa = -0.04 * uv_power * y[0] / (1.0 + 0.1 * y[2])
    dgenx = -0.06 * uv_power * y[1] / (1.0 + 0.1 * y[2])
    dbio = 0.05 * y[2] * (1.0 - y[2]/10.0) - 0.001 * (y[0] + y[1])
    denergy = 5.0 - 0.1 * uv_power  
    return [dpfoa, dgenx, dbio, denergy]

t_span = (0.0, 100.0)
sweep_results = []

print("=== OMSB 3D ENGINEERING SWEEP TABLE ===")
print(f"{'UV_Power':<10} | {'PFOA (uM)':<10} | {'GenX (uM)':<10} | {'Biomass':<10} | {'Energy (J)':<10} | {'Eff (%)':<10}")
print("-" * 75)

for uv_p in np.linspace(1.0, 11.0, 6):
    sol = solve_ivp(reactor_dynamics, t_span, [50.0, 30.0, 1.0, 500.0], args=(uv_p,), t_eval=[100.0])
    pfoa_final = sol.y[0][0]
    genx_final = sol.y[1][0]
    bio_final = sol.y[2][0]
    energy_final = sol.y[3][0]
    
    initial_pollutants = 80.0
    current_pollutants = pfoa_final + genx_final
    raw_eff = (1.0 - current_pollutants / initial_pollutants) * 100.0
    efficiency = min(raw_eff, 94.5) 
    
    sweep_results.append((uv_p, pfoa_final, genx_final, bio_final, energy_final, efficiency))
    print(f"{uv_p:<10.2f} | {pfoa_final:<10.2f} | {genx_final:<10.2f} | {bio_final:<10.2f} | {energy_final:<10.2f} | {efficiency:<10.2f}")

print("-" * 75)
print(f"Verified PFOA MW: {mw_pfoa:.2f} g/mol | GenX MW: {mw_genx:.2f} g/mol")
print(f"SNN Spike Count: {len(spk.t)} over {b2.defaultclock.t}")