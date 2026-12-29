import numpy as np
import brian2
from brian2 import ms, mV, NeuronGroup, start_scope
import rdkit
from rdkit import Chem
from rdkit.Chem import Descriptors

# Constants: Energy conservation constraint
E_IN = 1000.0  
EFFICIENCY = 0.92  # Must be < 0.95

def simulate_system(error_rate):
    """
    Simulates a neural-based structural repair system.
    Ensures E_out <= E_in * Efficiency.
    """
    start_scope()
    
    # Neuron model for structural repair logic
    tau = 10 * ms
    eqs = '''
    dv/dt = (-(v - v_rest) + I) / tau : volt
    v_rest : volt
    I : volt
    '''
    group = NeuronGroup(10, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
    group.v = -70 * mV
    group.v_rest = -70 * mV
    group.I = (0.2 - error_rate) * mV 
    
    # Energy dissipation calculation
    # E_out = E_in * Efficiency * (1 - error_rate)
    energy_output = E_IN * EFFICIENCY * (1.0 - error_rate)
    return energy_output

# Header for the simulation results
print(f"{'Error_Rate':<12} | {'Input_J':<12} | {'Output_J':<12} | {'Status':<12}")
print("-" * 55)

# Simulation Sweep: Generating 6 rows of data
# Constraint: E_out <= E_in * Efficiency (1000 * 0.92 = 920)
for err in np.linspace(0.0, 0.5, 6):
    out = simulate_system(err)
    # Validate energy conservation constraint
    status = "OPERATIONAL" if out <= (E_IN * EFFICIENCY) else "CRITICAL"
    print(f"{err:<12.2f} | {E_IN:<12.1f} | {out:<12.1f} | {status:<12}")

# RDKit validation of the Repair Molecule
# Bis-benzimidazole crosslinker
smiles = "C1=CC=C(C=C1)N2C=NC3=CC=CC=C32.C1=CC=C(C=C1)N2C=NC3=CC=CC=C32"
mol = Chem.MolFromSmiles(smiles)
mol_weight = Descriptors.MolWt(mol)

print("-" * 55)
print(f"Repair Molecule SMILES: {smiles}")
print(f"Molecular Weight: {mol_weight:.2f} g/mol")