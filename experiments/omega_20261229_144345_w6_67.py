import numpy as np
import brian2 as b2
from rdkit import Chem
from rdkit.Chem import Descriptors
import pandas as pd

# Reset Brian2 scope to prevent initialization conflicts
b2.seed(42)
b2.prefs.codegen.target = 'numpy'

# Define the molecular scaffold
smiles = "CC(CC1=CC=CC=C1)CC(CC2=CC=CC=C2)CC(CC3=CC=CC=C3)C"
mol = Chem.MolFromSmiles(smiles)
mw = Descriptors.MolWt(mol)

# SNN simulation
b2.start_scope()
tau = 20*b2.ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
neurons = b2.NeuronGroup(5, eqs, threshold='v > 1', reset='v = 0', method='euler')
neurons.I = [0.2, 0.4, 0.6, 0.8, 1.0]
mon = b2.SpikeMonitor(neurons)
b2.run(100*b2.ms)

# Physics simulation: Efficiency calculation
def calculate_system_efficiency(firing_rate, mol_weight):
    # Efficiency constrained < 95%
    base_eff = 0.94
    penalty = np.abs(0.5 - firing_rate) * 0.05
    return base_eff - penalty

# Generate 5 rows of data
rates = [0.3, 0.4, 0.5, 0.6, 0.7]
results = []
for r in rates:
    eff = calculate_system_efficiency(r, mw)
    results.append({
        'Input_Rate': r, 
        'Efficiency': round(eff, 4), 
        'MW_Constraint': round(mw, 2),
        'Status': 'Active' if eff > 0.9 else 'Stable'
    })

df = pd.DataFrame(results)
print(df.to_string(index=False))