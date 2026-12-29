import numpy as np
import sympy as sp
from scipy.constants import mu_0, k, epsilon_0
from rdkit import Chem
from rdkit.Chem import Descriptors

def simulate_omega_transport():
    smiles = "O=C(CN(CCN(CC(=O)[O-])CC(=O)[O-])CC(=O)[O-])[O-]"
    mol = Chem.MolFromSmiles(smiles)
    mw = Descriptors.MolWt(mol)
    
    T = sp.Symbol('T', positive=True)
    B = sp.Symbol('B', positive=True)
    chi = mu_0 * (5.0)**2 / (3 * k * T) 
    chi_func = sp.lambdify((T,), chi.subs(B, 1.0), 'numpy')
    
    temps = np.linspace(290, 310, 5)
    susceptibilities = chi_func(temps)
    velocities = susceptibilities * (1e-3 / mu_0) * 1.5
    
    print(f"{'Temp (K)':<12} | {'Mass (g/mol)':<14} | {'Chi (SI)':<12} | {'Vel (m/s)':<10}")
    print("-" * 56)
    for t, chi_val, v in zip(temps, susceptibilities, velocities):
        print(f"{t:<12.1f} | {mw:<14.2f} | {chi_val:<12.2e} | {v:<10.4f}")

if __name__ == "__main__":
    simulate_omega_transport()