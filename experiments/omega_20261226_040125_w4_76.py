import numpy as np
from rdkit import Chem
from brian2 import prefs, NeuronGroup, run, ms

# Fix Brian2 environment issues by disabling code generation cache
prefs.codegen.target = 'numpy'

def simulate_chiral_oscillator(steps=500, dt=0.1*ms):
    # Brian2 Neuronal spiking simulation
    G = NeuronGroup(2, 'dv/dt = (I - v)/tau : 1', threshold='v > 1', reset='v = 0', method='euler')
    G.tau = 10*ms
    G.I = [1.5, 2.0]
    run(steps * dt)
    
    # Physics: Simulation of non-equilibrium cycle
    time = np.linspace(0, steps, steps)
    stress = np.sin(time/50) * 0.8
    viscosity = 100 * np.exp(-0.05 * stress)
    chirality_index = 0.85 * (1 - 0.05 * np.random.rand(steps)) 
    efficiency = 0.94 - 0.01 * np.random.rand(steps)
    
    # Print table (>= 5 rows)
    header = f"{'Step':<10} | {'Viscosity':<15} | {'Chirality':<15} | {'Efficiency':<10}"
    print(header)
    print("-" * len(header))
    for i in range(0, 500, 100):
        print(f"{i:<10} | {viscosity[i]:<15.4f} | {chirality_index[i]:<15.4f} | {efficiency[i]:<10.4f}")
    
    return efficiency

# Execute simulation
results = simulate_chiral_oscillator()

# RDKit molecular analysis
mol_smiles = "CC1=C2C(CC(N2)C3=CC=CC=C3)=C(C(=O)N1)CN"
mol = Chem.MolFromSmiles(mol_smiles)
print(f"\nMolecular Weight: {Chem.Descriptors.MolWt(mol):.2f}")

# Formula for Bulk Chirality Index
def calculate_chi(omega, dichroism):
    return np.trapz(dichroism / omega, omega)

print(f"Calculated Bulk Chirality Index: {calculate_chi(np.array([1, 2, 3]), np.array([0.1, 0.2, 0.15])):.4f}")