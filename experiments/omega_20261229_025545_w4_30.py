import numpy as np
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors
from scipy.constants import c, h

def run_simulation():
    voltages = np.linspace(0.1, 1.0, 5)
    smiles = "CCO"
    mol = Chem.MolFromSmiles(smiles)
    mw = rdMolDescriptors.CalcExactMolWt(mol)
    
    results = []
    for v in voltages:
        energy = v * 1.6e-19
        freq = energy / h
        eff = min(94.9, (c / (freq * 1e-9 + 1e-5)) * 1e-4 + mw * 0.1)
        results.append((v, mw, freq, eff))
        
    print("Voltage(V) | MW(g/mol) | Freq(Hz) | Eff(%)")
    print("-" * 40)
    for r in results:
        print(f"{r[0]:.2f}       | {r[1]:.2f}    | {r[2]:.2e} | {r[3]:.2f}")

run_simulation()