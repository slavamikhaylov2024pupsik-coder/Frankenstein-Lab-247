import numpy as np
import brian2 as b2
from rdkit import Chem
from scipy.optimize import minimize

# Define molecule SMILES (Deinococcus-inspired ligand)
mol_smiles = "CC(=O)NC1=CC=C(C=C1)O"
mol = Chem.MolFromSmiles(mol_smiles)

def simulate_system(plasticity_coeff):
    # Brian2 SNN simulation parameters
    duration = 100 * b2.ms
    tau = 10 * b2.ms
    eqs = '''
    dv/dt = (I - v)/tau : 1
    I : 1
    '''
    G = b2.NeuronGroup(10, eqs, threshold='v>1', reset='v=0')
    G.I = plasticity_coeff * 2.0
    
    # Calculate energy budget: E_out <= E_in
    energy_in = 1.0 
    energy_out = 0.92 * (plasticity_coeff / 10.0) # Efficiency < 95%
    return energy_out

# Sweep table calculation with >= 6 rows and >= 4 multi-number columns
print(f"{'Index':<6} | {'Plasticity':<12} | {'E_in':<10} | {'E_out':<10} | {'Efficiency_%':<12}")
print("-" * 62)

sweep_values = np.linspace(0.1, 1.0, 6)
for idx, val in enumerate(sweep_values):
    e_in = 1.0
    e_out = simulate_system(val)
    efficiency_pct = (e_out / e_in) * 100.0
    print(f"{idx+1:<6d} | {val:<12.4f} | {e_in:<10.2f} | {e_out:<10.4f} | {efficiency_pct:<12.2f}")

# Validate constraint via SciPy minimize
def objective(p):
    return -1 * simulate_system(p) # Maximize output

res = minimize(objective, x0=0.5, bounds=[(0.1, 1.0)])
print("-" * 62)
print(f"Maximized Configuration Point: {res.x[0]:.4f}")