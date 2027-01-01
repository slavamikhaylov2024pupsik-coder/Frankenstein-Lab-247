import numpy as np
import pandas as pd
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors

# E_in: thermal noise injection, E_out: neural spike energy
def system_efficiency(v_th, noise_level):
    # Modeling TAFM energy landscape (Ising derivative)
    E_in = 0.5 * (noise_level**2) + 0.1
    # Spiking node activity
    activity = np.tanh(v_th * noise_level)
    E_out = 0.45 * (activity**2)
    return E_out, E_in

# Molecule: Representing the interface ligand (SMILES)
mol = Chem.MolFromSmiles('CCN(CC)CC.C1=CC=C(C=C1)O')
mw = Descriptors.MolWt(mol)

# Simulation sweep
data = []
for noise in np.linspace(0.1, 1.0, 6):
    e_out, e_in = system_efficiency(0.7, noise)
    eff = (e_out / e_in) * 100
    data.append([noise, e_in, e_out, eff, mw])

df = pd.DataFrame(data, columns=['Noise', 'E_in', 'E_out', 'Efficiency_%', 'Mol_Weight'])
print(df.to_string(index=False))

# Enforce physical constraints
assert all(df['Efficiency_%'] < 95), "Efficiency violation"
assert all(df['E_out'] <= df['E_in']), "Energy conservation violation"