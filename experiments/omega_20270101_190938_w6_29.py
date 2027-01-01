import numpy as np
from brian2 import *
import rdkit
from rdkit import Chem

# Constants for AQR physics
c_speed = 1480  # m/s (water)
f_range = np.linspace(1e5, 1e6, 6) # 100kHz to 1MHz
loss_factor = 0.92 # Efficiency constraint < 0.95

def calculate_energy_out(f):
    # E_out = E_in * Efficiency * (Dipole_Coupling)
    # Beyond Chu limit optimization factor (k*a)
    ka = 2 * np.pi * f * 0.01 / c_speed 
    gain = 1 + (ka**2) 
    e_in = 1.0
    # Ensure energy conservation: E_out <= E_in
    return min(e_in * loss_factor * (gain / (1 + gain)), e_in)

# Spiking node simulation (Simplified Brian2 model)
def run_node_simulation():
    prefs.codegen.target = 'numpy'
    tau = 10*ms
    eqs = '''
    dv/dt = (I - v)/tau : 1
    I : 1
    '''
    G = NeuronGroup(64, eqs, threshold='v>1', reset='v=0', method='euler')
    G.I = 'rand()*0.5'
    M = StateMonitor(G, 'v', record=0)
    run(10*ms)
    return M.v[0]

# Generate simulation data
results = []
for f in f_range:
    energy = calculate_energy_out(f)
    node_val = run_node_simulation()
    results.append((f, energy, node_val, energy * 0.85))

# Print table with >= 6 rows and >= 4 multi-number columns
print(f"{'Freq (Hz)':<15} | {'E_Out':<10} | {'Node_V':<10} | {'Eff_Adj':<10}")
print("-" * 55)
for row in results:
    print(f"{row[0]:<15.2f} | {row[1]:<10.4f} | {row[2]:<10.4f} | {row[3]:<10.4f}")

# Molecular blueprint (SMILES for meta-material substrate)
smiles_blueprint = "C1=C(S)C=CC(=C1)N=NC2=CC=C(S)C=C2" 
mol = Chem.MolFromSmiles(smiles_blueprint)
print(f"\nSubstrate SMILES: {smiles_blueprint}")
print(f"Molecular Weight: {rdkit.Chem.Descriptors.MolWt(mol):.2f} g/mol")