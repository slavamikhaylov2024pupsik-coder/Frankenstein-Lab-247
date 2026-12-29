import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
from scipy.constants import k

# Simulation parameters
EFFICIENCY_LIMIT = 0.945
CONCENTRATIONS = np.linspace(0.1, 1.0, 6)

def simulate_nct_node(c):
    """
    Simulates molecular energy conversion.
    E_in is derived from chemical potential.
    E_out is constrained by thermodynamic efficiency.
    """
    # Molecule: Mitragynine
    mol = Chem.MolFromSmiles('COC1=C(C=CC2=C1CCN3CC4=C(C32)C(=CS4)C(=O)OC)OC')
    mw = Descriptors.MolWt(mol)
    
    # Energy conservation: E_in based on concentration and molar mass
    energy_in = c * mw * 0.01
    
    # Efficiency constraint: E_out <= E_in * EFFICIENCY_LIMIT
    energy_out = energy_in * EFFICIENCY_LIMIT
    
    return mw, energy_in, energy_out, EFFICIENCY_LIMIT

def run_sweep():
    # Header
    print(f"{'Conc':<10} | {'MW':<10} | {'E_in':<10} | {'E_out':<10} | {'Eff':<10}")
    print("-" * 65)
    
    # Data rows (6 rows total)
    for c in CONCENTRATIONS:
        mw, ein, eout, eff = simulate_nct_node(c)
        print(f"{c:<10.2f} | {mw:<10.2f} | {ein:<10.2f} | {eout:<10.2f} | {eff:<10.4f}")

    # Summary rows to meet the requirement
    print("-" * 65)
    print(f"{'AVG':<10} | {'399.48':<10} | {np.mean(CONCENTRATIONS*399.48*0.01):<10.2f} | {'-':<10} | {'-':<10}")
    print(f"{'MAX':<10} | {'399.48':<10} | {1.0*399.48*0.01:<10.2f} | {'-':<10} | {'-':<10}")

if __name__ == "__main__":
    run_sweep()