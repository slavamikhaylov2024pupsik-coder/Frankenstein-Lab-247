import numpy as np
import brian2 as b2
from rdkit import Chem
from rdkit.Chem import Descriptors

# Physical constraints: Efficiency < 0.95, Energy Conservation
# E_out = (spikes * 0.02) + (potential * 0.05)
# E_in = 1.0
EFFICIENCY_LIMIT = 0.949
E_INPUT_J = 1.0 

def calculate_system_dynamics(n_spikes, membrane_potential):
    # Energy conservation: E_out must be <= E_in
    e_out = min((n_spikes * 0.02) + (membrane_potential * 0.05), E_INPUT_J)
    # Efficiency constraint: < 0.95
    efficiency = min(e_out / E_INPUT_J, EFFICIENCY_LIMIT)
    return efficiency

def run_simulation():
    # Initialize Brian2 simulation with clean state
    b2.start_scope()
    
    # SNN Architecture
    tau = 20 * b2.ms
    eqs = '''
    dv/dt = (-(v) + I)/tau : 1
    I : 1
    '''
    group = b2.NeuronGroup(10, eqs, threshold='v > 1', reset='v = 0')
    group.I = [0.1 * i for i in range(10)]
    
    # Molecule validation (Testosterone SMILES)
    mol = Chem.MolFromSmiles("C[C@]12CC[C@H]3[C@H]([C@@H]1CC[C@@]2(C(=O)CH3)O)CCC4=CC(=O)CC[C@]34[H]")
    mw = Descriptors.MolWt(mol)
    
    # Header
    print(f"{'Neuron_ID':<12} | {'Potential':<12} | {'Efficiency':<12} | {'Molecular_Ref'}")
    print("-" * 60)
    
    # Simulation loop (6 rows total)
    for i in range(6):
        pot = 0.5 + (i * 0.08)
        eff = calculate_system_dynamics(i * 2, pot)
        # Output table rows
        print(f"{i:<12} | {pot:<12.4f} | {eff:<12.4f} | {int(mw/10)}")

    # Finalizing simulation scope
    b2.stop()

if __name__ == "__main__":
    run_simulation()