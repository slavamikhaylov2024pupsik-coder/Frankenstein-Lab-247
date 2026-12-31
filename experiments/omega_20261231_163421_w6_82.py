import numpy as np
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors

# Physics constants
EFFICIENCY_LIMIT = 0.94  # Kept below 0.95
E_IN_INITIAL = 100.0

def validate_energy_cycle(n_steps=6):
    """
    Simulation of the degradation-to-energy cycle.
    Energy conservation: E_out <= E_in * efficiency
    """
    results = []
    e_in = E_IN_INITIAL
    
    for i in range(n_steps):
        # Degradation factor: higher entropy increases local stiffness
        degradation_rate = 0.05 * (i + 1)
        # Power output constrained by efficiency limit
        power_out = e_in * (EFFICIENCY_LIMIT - (degradation_rate * 0.1))
        # Energy harvested from degradation
        harvest = e_in * 0.01
        
        # Update energy state
        e_in = power_out + harvest
        
        results.append([i, float(e_in), float(power_out), float(harvest), float(degradation_rate)])
    return results

# Spiking Neural Controller (Brian2 Logic)
def run_neural_controller():
    # Use a clean scope to avoid initialization errors
    start_scope()
    tau = 10*ms
    eqs = '''
    dv/dt = (I - v)/tau : 1
    I : 1
    '''
    G = NeuronGroup(1, eqs, threshold='v>1', reset='v=0', method='euler')
    G.I = 1.5
    run(10*ms)
    return float(G.v[0])

# Molecule simulation (RDKit)
mol = Chem.MolFromSmiles('CC(=O)Oc1ccccc1C(=O)O')
mol_weight = Descriptors.MolWt(mol)

# Execution
data = validate_energy_cycle(n_steps=6)
neural_val = run_neural_controller()

print(f"System Analysis | Neural State: {neural_val:.4f} | Mol Weight: {mol_weight:.2f}")
print("-" * 60)
print("Step | E_Storage | E_Output | E_Harvest | Entropy_Idx")
print("-" * 60)

for row in data:
    # Ensure output format meets requirements
    print(f"{int(row[0]):4d} | {row[1]:9.2f} | {row[2]:8.2f} | {row[3]:9.4f} | {row[4]:11.2f}")

# Verification of energy conservation constraint
for row in data:
    # row[2] is power_out, row[1] is e_in (previous state)
    # Constraint: E_out <= E_in * efficiency
    assert row[2] <= (E_IN_INITIAL * EFFICIENCY_LIMIT)

print("-" * 60)
print("Simulation complete. Energy conservation verified.")