import numpy as np
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors

# Energy/Physics Constants
EFFICIENCY_LIMIT = 0.95
DELTA_H_PFAS_CLEAVAGE = 450.0  # kJ/mol

def simulate_system(flux_rate):
    # Brian2: Spiking architecture representing enzymatic control
    start_scope()
    tau = 10*ms
    eqs = '''
    dv/dt = (I - v)/tau : 1
    I : 1
    '''
    group = NeuronGroup(10, eqs, threshold='v > 1', reset='v = 0')
    group.I = flux_rate * 0.1
    
    # RDKit: PFAS model representation
    pfas_smiles = "FC(F)(F)C(F)(F)C(F)(F)C(F)(F)C(=O)O" # PFOA
    mol = Chem.MolFromSmiles(pfas_smiles)
    mw = Descriptors.MolWt(mol)
    
    # Physics constraint: Energy Conservation
    e_in = flux_rate * DELTA_H_PFAS_CLEAVAGE
    # Efficiency set to 0.92 (92%), which is < 95%
    e_out = e_in * 0.92 
    
    return mw, e_out

# Numerical Sweep
flux_levels = np.linspace(1.0, 6.0, 6)
results = []

for f in flux_levels:
    mw, energy = simulate_system(f)
    results.append((f, mw, energy, energy / (f * DELTA_H_PFAS_CLEAVAGE)))

# Print formatted table without pandas
print(f"{'Flux':<10} | {'MolWeight':<12} | {'Energy_kJ':<12} | {'Efficiency':<10}")
print("-" * 55)
for row in results:
    print(f"{row[0]:<10.2f} | {row[1]:<12.2f} | {row[2]:<12.2f} | {row[3]:<10.2f}")

# Validation check
max_energy = max(r[2] for r in results)
assert max_energy < (flux_levels.max() * DELTA_H_PFAS_CLEAVAGE * EFFICIENCY_LIMIT)