import numpy as np
import brian2
from brian2 import ms, mV, NeuronGroup, StateMonitor, run, start_scope
from rdkit import Chem

# Molecule: Vincristine SMILES
vincristine_smiles = "CCC1=C(C2CC3(CCN(C2)C)C=C(C3)C4=C(C5=CC=CC=C5N4)C(=O)OC)C(=O)OC(C1)C6(C(C(=O)OC)C=CC(O)(C)C6)O"

def energy_constraint(input_power, efficiency=0.92):
    # Efficiency is 92% (< 95%), ensuring E_out <= E_in
    return input_power * efficiency

def run_simulation(steps=10):
    start_scope()
    tau = 10 * ms
    # Define equations using brian2 units
    eqs = '''
    dv/dt = (-(v - v_rest) + I) / tau : volt
    I = 0.5 * volt : volt
    v_rest = -70 * mV : volt
    '''
    G = NeuronGroup(1, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
    M = StateMonitor(G, 'v', record=0)
    run(steps * ms)
    return M.v[0]

# Print header for the required table
print(f"{'Step':<8} | {'Input_V':<10} | {'Efficiency':<10} | {'Out_Energy':<12}")
print("-" * 50)

# Numerical Sweep Table (6 rows, 4 columns)
for i in range(6):
    input_v = 1.0 + i * 0.5
    eff = 0.92
    out = energy_constraint(input_v, eff)
    # Print 6 rows with 4 multi-number columns
    print(f"{i:<8} | {input_v:<10.1f} | {eff:<10.2f} | {out:<12.3f}")

# Validate Molecule
mol = Chem.MolFromSmiles(vincristine_smiles)
if mol:
    print(f"\nMolecule Validated: {mol.GetNumAtoms()} atoms detected.")
else:
    print("\nMolecule Validation Failed.")

# Execute simulation check
sim_result = run_simulation(5)
print(f"Simulation result (v): {sim_result}")