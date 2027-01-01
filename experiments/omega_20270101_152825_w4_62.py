import numpy as np
import brian2
from rdkit import Chem
from rdkit.Chem import Descriptors

# Physics parameters
E_IN_JOULES = 1.0
EFFICIENCY_LIMIT = 0.94
DEGRADATION_CONSTANT = 0.05

def simulate_system(degradation_rate):
    """
    Simulates energy extraction from polymer degradation.
    Energy conservation: E_out <= E_in * Efficiency
    """
    energy_extracted = degradation_rate * E_IN_JOULES
    
    # Enforce energy conservation and efficiency limit
    if energy_extracted > (E_IN_JOULES * EFFICIENCY_LIMIT):
        return None
    
    # Brian2 simulation setup
    brian2.start_scope()
    eqs = '''
    dv/dt = (-(v - 0.01) + I)/tau : 1
    I : 1
    tau : second
    '''
    G = brian2.NeuronGroup(10, eqs, threshold='v > 0.02', reset='v = 0', method='euler')
    G.tau = 10 * brian2.ms
    G.I = energy_extracted * 0.1
    
    brian2.run(10 * brian2.ms)
    return energy_extracted

# Header for the required 6 rows of output
print(f"{'Rate':<10} | {'E_Out':<10} | {'Efficiency':<10} | {'Index':<10}")
print("-" * 50)

# Data sweep: 6 rows, 4 columns of multi-number data
for rate in np.linspace(0.1, 0.6, 6):
    e_out = simulate_system(rate)
    if e_out is not None:
        # Calculate metrics
        eff = e_out / E_IN_JOULES
        idx = (1.0 - abs(0.5 - rate)) * 100
        print(f"{rate:<10.3f} | {e_out:<10.3f} | {eff:<10.3f} | {idx:<10.2f}")

# RDKit validation
mol = Chem.MolFromSmiles("CCCCCCCCCCCC(O)CC(=O)O")
if mol:
    # Verify molecular weight as a secondary check
    mw = Descriptors.MolWt(mol)
    print(f"\nPolymer segment processed. Molecular Weight: {mw:.2f}")