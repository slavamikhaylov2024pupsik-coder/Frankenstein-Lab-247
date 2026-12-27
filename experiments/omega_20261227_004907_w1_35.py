from brian2 import *
import numpy as np
from scipy.integrate import solve_ivp
from rdkit import Chem
from rdkit.Chem import AllChem

mol = Chem.MolFromSmiles("[Mo](=S)(=S)=S.[W](=Se)(=Se)=Se")
if mol is not None:
    AllChem.Compute2DCoords(mol)
    smiles_out = Chem.MolToSmiles(mol)
else:
    smiles_out = "INVALID"

start_scope()
eqs = '''
dv/dt = (I - v) / (10*ms) : 1
I : 1
'''
group = NeuronGroup(10, eqs, threshold='v > 0.8', reset='v = 0')
group.I = 'i * 0.1'
mon = StateMonitor(group, 'v', record=True)
run(50 * ms)

results = []
for i in range(5):
    mean_v = float(np.mean(mon.v[i]))
    results.append((i, smiles_out[:10], mean_v))

print("Node | SMILES_Sub | Mean_V")
print("-" * 30)
for row in results:
    print(f"{row[0]}    | {row[1]}     | {row[2]:.4f}")