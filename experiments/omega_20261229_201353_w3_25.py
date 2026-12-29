import numpy as np
import brian2 as b2
from rdkit import Chem
from rdkit.Chem import Descriptors

# Constants for thermodynamic constraints
EFFICIENCY_LIMIT = 0.95

def simulate_system(degradation_rate):
    """
    Simulation of energy flux: E_in (input) -> E_out (output)
    Rigid-Fluid cycle: E_out = E_in * (1 - degradation_rate) * efficiency
    """
    e_in = 100.0
    efficiency = 0.85 
    
    # Physics: Energy conservation and degradation entropy
    e_out = e_in * (1.0 - degradation_rate) * efficiency
    entropy_production = e_in * degradation_rate
    
    return e_in, e_out, entropy_production

# RDKit validation of the structural monomer
monomer_smiles = "C1=CC=C(C=C1)N=C(C)C2=CC=CC=C2"
mol = Chem.MolFromSmiles(monomer_smiles)
mw = Descriptors.MolWt(mol)

# Print header
print(f"{'Rate':<6} | {'E_In':<6} | {'E_Out':<6} | {'Entropy':<8} | {'Efficiency'}")
print("-" * 50)

# Simulation loop
for rate in np.linspace(0.05, 0.30, 6):
    e_in, e_out, entropy = simulate_system(rate)
    # Calculate actual efficiency metric
    current_efficiency = e_out / e_in
    # Determine state based on physical constraints
    state_metric = "OPERATIONAL" if current_efficiency <= EFFICIENCY_LIMIT else "CRITICAL"
    
    print(f"{rate:<6.2f} | {e_in:<6.1f} | {e_out:<6.2f} | {entropy:<8.2f} | {current_efficiency:.2%}")

# Brian2 SNN logic for control loop
b2.start_scope()
eqs = """
dv/dt = (I - v) / tau : 1
I : 1
tau : second
"""
G = b2.NeuronGroup(10, eqs, threshold='v>1', reset='v=0')
G.tau = 10 * b2.ms
G.I = 2.0
M = b2.SpikeMonitor(G)
b2.run(100 * b2.ms)

# Final system status report
if len(M.t) > 0:
    print("-" * 50)
    print(f"SNN Controller Status: {len(M.t)} spikes detected.")
    print(f"System Molecular Weight: {mw:.2f} g/mol")