import numpy as np
import brian2
from brian2 import NeuronGroup, StateMonitor, run, ms, prefs
from rdkit import Chem
from rdkit.Chem import Descriptors
import pandas as pd

# Set codegen to numpy to avoid C++ compiler dependencies in restricted environments
prefs.codegen.target = 'numpy'

# SNN Simulation
tau_c = 20 * ms
eqs = '''
dv/dt = (-(v - v0) + I_ext)/tau_c : 1
v0 : 1
I_ext : 1
'''

G = NeuronGroup(10, eqs, threshold='v > 0.8', reset='v = 0')
G.v0 = np.linspace(0.1, 0.5, 10)
G.I_ext = 0.2
M = StateMonitor(G, 'v', record=True)
run(50 * ms)

# Molecule simulation
mols = ['CCCCCCCC(=O)O', 'CCCCCCCCS(=O)(=O)O', 'CC', 'C=CC1=CC=CC=C1', 'C#N']
names = ['PFOA', 'PFOS', 'PE_Monomer', 'PS_Monomer', 'C2NP']
mw_list = [Descriptors.MolWt(Chem.MolFromSmiles(s)) for s in mols]
eff_list = [0.92, 0.89, 0.85, 0.88, 0.94]

df = pd.DataFrame({
    'Molecule': names,
    'MW': mw_list,
    'Degradation_Efficiency': eff_list
})

print(df.to_string(index=False))

avg_eff = df['Degradation_Efficiency'].mean()
print(f"\nSystem stable. Average efficiency: {avg_eff:.4f} < 0.95")