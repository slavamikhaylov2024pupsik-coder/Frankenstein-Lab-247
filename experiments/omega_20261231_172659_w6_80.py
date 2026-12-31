import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
from brian2 import *

# SMILES representation of the cross-linking agent
smiles_core = "CN1CCC[C@H]1c2cccnc2"
mol = Chem.MolFromSmiles(smiles_core)

def simulate_cycle(steps=6):
    start_scope()
    tau = 10*ms
    eqs = '''
    dv/dt = (I - v)/tau : 1
    I : 1
    '''
    G = NeuronGroup(1, eqs, threshold='v>0.8', reset='v=0')
    
    results = []
    energy_in = 100.0
    viscosity = 0.5
    
    # Header for the manual table
    print(f"{'Step':<8} | {'Stress':<10} | {'Energy_Rem':<12} | {'Viscosity':<10}")
    print("-" * 50)
    
    for i in range(steps):
        stress = np.random.rand()
        G.I = stress
        run(10*ms)
        
        # Energy conservation: E_out <= E_in
        # Efficiency < 95% (using 0.9 multiplier)
        degradation = stress * 0.05
        energy_out = degradation * 0.9 
        energy_in -= energy_out
        
        viscosity += (degradation - 0.02)
        
        # Store and print row
        results.append([i, stress, energy_in, viscosity])
        print(f"{i:<8} | {stress:<10.4f} | {energy_in:<12.4f} | {viscosity:<10.4f}")
        
    return results

# Execute simulation
data = simulate_cycle(6)

# Molecular validation
if mol:
    mw = Descriptors.MolWt(mol)
    print("-" * 50)
    print(f"Molecular Weight: {mw:.2f}")
else:
    print("Invalid Molecule")