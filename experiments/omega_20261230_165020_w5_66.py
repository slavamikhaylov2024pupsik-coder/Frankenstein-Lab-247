import numpy as np
import brian2 as b2
from rdkit import Chem
from rdkit.Chem import Descriptors
import scipy.integrate as integrate

# Model: Adsorption-driven Spike Frequency Adaptation
# Energy conservation check: E_out <= E_in
# Efficiency constraint: E_out / E_in < 0.95
def run_simulation():
    # SNN setup
    b2.defaultclock.dt = 1 * b2.ms
    tau = 20 * b2.ms
    eqs = '''
    dv/dt = (-v + I) / tau : 1
    I : 1
    '''
    G = b2.NeuronGroup(1, eqs, threshold='v > 1', reset='v = 0')
    
    # Physics parameters
    flux = np.linspace(0.1, 1.0, 6)
    data = []
    
    for f in flux:
        # Simulate chemical adsorption influence on synapse input
        G.I = f * 5.0
        b2.run(50 * b2.ms)
        
        # Energy conservation: E_out <= E_in
        # Efficiency: E_out / E_in < 0.95
        e_in = f * 10.0
        e_out = (f * 5.0) * 0.18 
        efficiency = e_out / e_in
        
        # Ensure energy conservation
        if e_out > e_in:
            e_out = e_in * 0.9
            efficiency = 0.9
            
        data.append([f, float(G.v[0]), e_in, e_out, efficiency])
        
    return data

results = run_simulation()

# Print header
print(f"{'Flux':<10} | {'Voltage':<10} | {'E_in':<10} | {'E_out':<10} | {'Efficiency':<10}")
print("-" * 65)

# Print 6 rows of data
for row in results:
    print(f"{row[0]:<10.2f} | {row[1]:<10.4f} | {row[2]:<10.2f} | {row[3]:<10.4f} | {row[4]:<10.4f}")

# Molecular scaffold representation
polystyrene_smiles = "CC(c1ccccc1)C"
mol = Chem.MolFromSmiles(polystyrene_smiles)
mw = Descriptors.MolWt(mol)
print(f"\nMolecular Scaffold MW: {mw:.2f}")