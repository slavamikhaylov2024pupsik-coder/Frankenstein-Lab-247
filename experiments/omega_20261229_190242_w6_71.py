import numpy as np
import scipy.constants as const
from rdkit import Chem
from rdkit.Chem import Descriptors
import sympy as sp

kavain_smiles = "COC1=CC(=O)OC(C1=CC=CC2=CC=CC=C2)=C"
mol = Chem.MolFromSmiles(kavain_smiles)
mw = Descriptors.MolWt(mol)

def simulate_oscillator():
    E_in = 1.0
    efficiency = 0.92  
    
    ion_var = sp.symbols('i')
    freq_expr = (ion_var * 100) / (mw / 200)
    
    ion_concentrations = np.linspace(0.1, 1.0, 6)
    results = []
    
    for ion in ion_concentrations:
        E_out = (E_in * efficiency) * (ion / 1.0)
        frequency = float(freq_expr.subs(ion_var, ion))
        results.append([ion, E_out, frequency, ion * 0.5])
        
    return results

data = simulate_oscillator()

print(f"{'Ion_Conc':<10} | {'Energy_Out':<12} | {'Freq_Hz':<10} | {'Flux':<10}")
print("-" * 50)

for row in data:
    print(f"{row[0]:.2f}       | {row[1]:.4f}       | {row[2]:.2f}      | {row[3]:.2f}")

for row in data:
    assert row[1] <= (1.0 * 0.95)
    assert row[1] <= 1.0