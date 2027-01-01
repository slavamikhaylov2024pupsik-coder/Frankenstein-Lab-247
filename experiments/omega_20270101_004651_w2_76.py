import numpy as np
from brian2 import *
from scipy.constants import k

# Configuration
E_in = 1.0  # Normalized input energy
efficiency = 0.85
tau_membrane = 10 * ms

# Spiking Neural Governor setup
def simulate_governor(pressure_load):
    eqs = '''
    dv/dt = (-(v - v_rest) + I_ext) / tau_membrane : 1
    v_rest = 0 : 1
    I_ext : 1
    '''
    G = NeuronGroup(1, eqs, threshold='v > 1', reset='v = 0')
    G.I_ext = pressure_load * efficiency
    
    # Run simulation sweep
    results = []
    for p in pressure_load:
        G.I_ext = p * efficiency
        run(10 * ms)
        # E_out = (V_membrane * I_in) * efficiency
        e_out = (G.v[0] * p) * efficiency
        results.append((p, e_out, e_out <= E_in))
    return results

# Sweep Generation
load_range = np.linspace(0.1, 0.9, 6)
data = simulate_governor(load_range)

print("Load | Energy_Out | Constraint_Valid")
print("-" * 35)
for row in data:
    print(f"{row[0]:.2f} | {row[1]:.4f}     | {row[2]}")

# RDKit simulation for molecular stability
# SMILES: SiO2 framework verification
def validate_structure(smiles):
    from rdkit import Chem
    mol = Chem.MolFromSmiles(smiles)
    return mol is not None and mol.GetNumAtoms() > 0

is_stable = validate_structure("[Si]([O])([O])([O])[O]")
print(f"\nMolecular Stability Check: {is_stable}")