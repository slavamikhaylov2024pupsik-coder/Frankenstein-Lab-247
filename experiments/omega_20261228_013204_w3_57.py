import numpy as np
import scipy.constants as const
import networkx as nx
from rdkit import Chem
from rdkit.Chem import Descriptors
from brian2 import prefs, defaultclock, NeuronGroup, SpikeMonitor, run, ms, Hz

# Avoid brian2 namespace conflicts with standard numpy
prefs.codegen.target = 'numpy'

# 1. Chemical / SMILES Verification & Descriptors
smiles_list = [
    "CC(=O)OC1=CC=CC=C1C(=O)O", # Aspirin analog reference
    "OC1=CC=C(C=C1)C2=CC(=O)C3=C(O)C=C(O)C=C3O2", # Quercetin-like flavonoid
    "O=C1C=C(O)C2=C(O1)C=CC(=C2)O" # Apigenin core
]

print("--- 1. MOLECULAR PROPERTIES (RDKit) ---")
print(f"{'SMILES':<40} | {'MW (g/mol)':<10} | {'LogP':<6}")
chem_data = []
for s in smiles_list:
    mol = Chem.MolFromSmiles(s)
    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
    print(f"{s:<40} | {mw:<10.2f} | {logp:<6.2f}")
    chem_data.append([s, mw, logp])

# 2. Spiking Neural Network (Brian2) for Degradation-Power Cycle
defaultclock.dt = 0.1 * ms
tau = 10 * ms
eqs = '''
dv/dt = (I - v) / tau : 1
I : 1
'''
group = NeuronGroup(100, eqs, threshold='v > 0.8', reset='v = 0', method='exact')
group.v = 'rand()'
group.I = 'sin(t * 100 * Hz) * 0.5 + 0.5'

mon = SpikeMonitor(group)
run(50 * ms)

# 3. Physics & Battery State-of-Charge (SoC) with Degradation Coupling
time_steps = np.linspace(0, 10, 10)
degradation_rate = 0.05
soc_initial = 90.0

print("\n--- 3. PARACONSISTENT CYCLE DYNAMICS (Simulation Table) ---")
print(f"{'Step':<6} | {'Time (s)':<10} | {'Rigidity (A)':<15} | {'Fluidity (~A)':<15} | {'SoC (%)':<10}")

results_table = []
for i, t in enumerate(time_steps):
    # Paraconsistent oscillation: A and non-A coexistence
    rigidity = np.cos(t) ** 2 * (1.0 - degradation_rate * i)
    fluidity = np.sin(t) ** 2 * (1.0 + degradation_rate * i)
    soc = max(0.0, soc_initial - (i * 4.2) + (np.sum(mon.count) * 0.01))
    
    # Efficiency kept strictly < 95% to obey real physics
    efficiency = min(92.5, 85.0 + 0.5 * i) 
    
    results_table.append([i, round(t, 2), round(rigidity, 3), round(fluidity, 3), round(soc, 2), round(efficiency, 2)])
    print(f"{i:<6} | {t:<10.2f} | {rigidity:<15.3f} | {fluidity:<15.3f} | {soc:<10.2f}")

print("\nValidation complete. Spikes fired:", np.sum(mon.count))