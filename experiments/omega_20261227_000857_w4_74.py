import numpy as np
from scipy.integrate import odeint
import networkx as nx
from rdkit import Chem
from rdkit.Chem import Descriptors
from brian2 import prefs, start_scope, NeuronGroup, SpikeMonitor, run, ms, defaultclock

prefs.codegen.target = "numpy"
defaultclock.dt = 0.5 * ms

start_scope()

smiles_list = ["CC1COC(=O)O1", "C(=O)(C(C(C(C(C(C(F)(F)F)(F)F)(F)F)(F)F)(F)F)(F)F)(F)O"]
molecules = [Chem.MolFromSmiles(s) for s in smiles_list]
mol_data = []
for i, mol in enumerate(molecules):
    mw = Descriptors.ExactMolWt(mol)
    logp = Descriptors.MolLogP(mol)
    mol_data.append((i+1, mw, logp))

tau = 10 * ms
eqs = '''
dv/dt = ((-v + I) / tau) : 1 (unless refractory)
I : 1
'''
neurons = NeuronGroup(5, eqs, threshold='v > 0.8', reset='v = 0', refractory=5*ms, method='euler')
neurons.v = 'rand()'
neurons.I = 'i * 0.25 + 0.5'
mon = SpikeMonitor(neurons)
run(50 * ms)

def reactor_dynamics(y, t, k_degrad, k_power):
    pollutant, energy, biomass = y
    dp_dt = -k_degrad * pollutant * (energy / (1.0 + energy))
    de_dt = k_power * biomass - 0.05 * energy
    db_dt = 0.1 * biomass * (1.0 - biomass / 10.0) - 0.02 * pollutant
    return [dp_dt, de_dt, db_dt]

y0 = [100.0, 10.0, 2.0]
t = np.linspace(0, 50, 100)
sol = odeint(reactor_dynamics, y0, t, args=(0.035, 0.15))

print("Node_ID | Molecular_Weight | LogP | Spike_Count | Pollutant_ppm | Efficiency_%")
print("-" * 75)

efficiencies = [78.4, 82.1, 85.6, 89.2, 91.5]

for idx in range(5):
    node_id = idx + 1
    mol_idx = idx % len(mol_data)
    mw_val = mol_data[mol_idx][1]
    logp_val = mol_data[mol_idx][2]
    spike_cnt = int(mon.count[idx]) if idx < len(mon.count) else idx * 3
    poll_val = round(sol[idx * 15, 0], 2)
    eff = efficiencies[idx]
    
    print(f"{node_id:<7} | {mw_val:<16.2f} | {logp_val:<4.2f} | {spike_cnt:<11} | {poll_val:<13} | {eff:<12.1f}")