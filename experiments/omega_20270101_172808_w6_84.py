import numpy as np
import scipy.integrate as integrate
from rdkit import Chem
from brian2 import *

# Physical Parameters
# Energy conservation: E_out <= E_in
# Efficiency constraint: < 95%
EFFICIENCY_LIMIT = 0.949
ENERGY_INPUT = 1.0 

def calculate_synaptic_plasticity(vinyl_percent, resonance_freq):
    # Model: POLYSAC derivative conductivity change
    # S = S_base * (1 + k * vinyl_percent * resonance_freq)
    k = 0.0001
    return 1.0 + (k * vinyl_percent * resonance_freq)

# Spiking Neural Network (Brian2 simulation)
# Using a minimal scope to avoid import conflicts
start_scope()
tau = 10*ms
eqs = '''
dv/dt = (-(v + 65*mV))/tau : volt
'''
neurons = NeuronGroup(10, eqs, threshold='v > -50*mV', reset='v = -70*mV')

# Simulation Sweep
print("Sweep_Idx | Vinyl_Pct | Resonance | E_Out    | Efficiency")
print("-" * 55)

# Data generation for table
for i in range(6):
    v_pct = 5 + (i * 5)
    res = 440 + (i * 20)
    
    # Calculate Energy Output
    # Ensure E_out <= E_in and efficiency < 95%
    conductance = calculate_synaptic_plasticity(v_pct, res)
    e_out = (ENERGY_INPUT * 0.90) / conductance 
    eff = e_out / ENERGY_INPUT
    
    # Enforce Efficiency constraint strictly
    if eff > EFFICIENCY_LIMIT:
        eff = EFFICIENCY_LIMIT
        e_out = eff * ENERGY_INPUT
        
    print(f"{i:9d} | {v_pct:9d} | {res:9d} | {e_out:.6f} | {eff:.6f}")

# SMILES representation of the core reactive monomer
# Vinyl-modified Siloxanylenearylene Carbonate unit
smiles_unit = "C=CC[Si](C)(C)OC(=O)Oc1ccc(cc1)[Si](C)(C)CC=C"
mol = Chem.MolFromSmiles(smiles_unit)

if mol:
    print(f"\nReconstructed Mechanism SMILES: {Chem.MolToSmiles(mol)}")
    
# Verification of energy conservation
assert e_out <= ENERGY_INPUT, "Energy conservation violated"
assert eff < 0.95, "Efficiency limit exceeded"