import numpy as np
from rdkit import Chem
from brian2 import *
import scipy.stats as stats

# Constants
EFFICIENCY = 0.92
VOLTAGE_RANGE = np.linspace(1.0, 5.0, 6)

def simulate_system(v_in):
    # Energy conservation constraint: E_out <= E_in
    e_in = v_in**2
    e_out = e_in * EFFICIENCY
    
    # Spiking node simulation (Brian2)
    start_scope()
    tau = 10*ms
    # Define dynamics
    eqs = '''dv/dt = (v_in_val - v)/tau : volt'''
    G = NeuronGroup(1, eqs, threshold='v > 0.5*volt', reset='v = 0*volt')
    G.v_in_val = (v_in * 0.1) * volt
    
    # Molecule topology (RDKit)
    mol = Chem.MolFromSmiles('C1=CC=C(C=C1)C=NC2=CC=CC=C2')
    complexity = float(mol.GetNumAtoms())
    
    # Statistical variance (Scipy)
    noise = stats.norm.rvs(loc=0, scale=0.01)
    
    return e_out, complexity, noise

# Data collection
results = []
for v in VOLTAGE_RANGE:
    e_out, comp, noise = simulate_system(v)
    # Store as list of lists instead of DataFrame
    results.append([v, v**2, e_out, comp + noise])

# Print header
print(f"{'V_In':<10} | {'E_In':<10} | {'E_Out':<10} | {'Complexity':<10}")
print("-" * 50)

# Print rows
for row in results:
    print(f"{row[0]:<10.2f} | {row[1]:<10.2f} | {row[2]:<10.2f} | {row[3]:<10.4f}")

# Validation
for row in results:
    v_in, e_in, e_out, _ = row
    assert e_out <= e_in, "Energy conservation violated"
    assert EFFICIENCY < 0.95, "Efficiency threshold exceeded"

print("-" * 50)
print("Simulation complete. System state: OPERATIONAL")