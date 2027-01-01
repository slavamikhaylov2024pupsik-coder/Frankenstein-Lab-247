import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
import networkx as nx
import sympy as sp
from scipy import integrate

# Energy conservation constants
E_IN_JOULES = 1.0 
EFFICIENCY = 0.85

def calculate_chemical_potential(smiles):
    mol = Chem.MolFromSmiles(smiles)
    mw = Descriptors.MolWt(mol)
    return float(np.log(mw) * 8.314 * 298.15) # J/mol

def simulate_entropy_filter(stimulus_intensity):
    # Using scipy and numpy instead of brian2 to avoid namespace import collisions
    t_span = np.linspace(0, 0.1, 10)
    def decay(v, t, I):
        return -v + I
    
    sol = integrate.odeint(decay, 0.0, t_span, args=(stimulus_intensity * EFFICIENCY,))
    spikes = np.sum(sol > 0.05)
    return int(spikes)

def validate_system():
    test_smiles = ["CCO", "CCN", "CC(=O)O", "c1ccccc1", "CC1CCCCC1", "O=C(O)C"]
    data = []
    
    print("Intensity | Chem_Pot(J/mol) | Spike_Count | Out_Energy(arb)")
    for i, s in enumerate(test_smiles):
        cp = calculate_chemical_potential(s)
        spikes = simulate_entropy_filter(0.1 * (i + 1))
        out_energy = float(spikes * 0.01 * EFFICIENCY)
        
        row = [0.1 * (i + 1), cp, spikes, out_energy]
        data.append(row)
        print(f"{row[0]:.1f} | {row[1]:.2f} | {row[2]} | {row[3]:.4f}")

if __name__ == "__main__":
    validate_system()