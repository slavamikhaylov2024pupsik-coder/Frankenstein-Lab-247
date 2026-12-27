import numpy as np
import scipy.constants as const
import networkx as nx
from rdkit import Chem
from rdkit.Chem import Descriptors
import os
os.environ['BRIAN_SETUP_NO_PYCC'] = '1'
from brian2 import prefs, start_scope, NeuronGroup, Synapses, run, ms

prefs.codegen.target = 'numpy'

smiles_list = [
    "O=C(C=C)OCCCN=NC1=CC=CC=C1",
    "CC(=O)OC1=CC=CC=C1"
]
mols = [Chem.MolFromSmiles(s) for s in smiles_list]
mw_vals = [Descriptors.MolWt(m) for m in mols]
logp_vals = [Descriptors.MolLogP(m) for m in mols]

time_steps = 100
t = np.linspace(0, 10, time_steps)
mass_initial = 100.0
degradation_rate = 0.02
mass = mass_initial * np.exp(-degradation_rate * t)
rigidity = 10.0 * (mass / mass_initial)**2
fluidity = 5.0 * (1.0 - (mass / mass_initial))
paraconsistent_index = rigidity * fluidity

start_scope()
tau = 10*ms
eqs = '''
dv/dt = (I - v) / tau : 1 (unless refractory)
I : 1
'''
group = NeuronGroup(6, eqs, threshold='v > 0.8', reset='v = 0', method='exact')
group.v = 'rand()'
s = Synapses(group, group, 'w : 1', on_pre='v += w')
s.connect(p=0.5)
s.w = 'rand() * 0.2'
run(50*ms)

efficiency_vals = 92.5 * (mass / mass_initial)
table_data = []
for i in range(0, time_steps, 20):
    table_data.append({
        "Step": i,
        "Mass_g": round(mass[i], 2),
        "Rigidity_GPa": round(rigidity[i], 3),
        "Fluidity_Pa_s": round(fluidity[i], 3),
        "Para_Index": round(paraconsistent_index[i], 3),
        "Efficiency_pct": round(efficiency_vals[i], 2)
    })

print("Step | Mass(g) | Rigidity | Fluidity | Para_Index | Eff(%)")
print("-" * 55)
for row in table_data:
    print(f"{row['Step']:4d} | {row['Mass_g']:7.2f} | {row['Rigidity_GPa']:8.3f} | {row['Fluidity_Pa_s']:8.3f} | {row['Para_Index']:10.3f} | {row['Efficiency_pct']:6.2f}")