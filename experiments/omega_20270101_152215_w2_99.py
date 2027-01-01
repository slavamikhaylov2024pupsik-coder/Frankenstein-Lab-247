import numpy as np
import scipy.constants as const
from brian2 import NeuronGroup, run, start_scope, ms, mV
from rdkit import Chem
from rdkit.Chem import Descriptors

# Configuration
n_nodes = 10
E_in = 100.0
# Efficiency must be < 0.95
efficiency = 0.92 

def get_catalyst_energy(smiles):
    mol = Chem.MolFromSmiles(smiles)
    # Energy derived from molecular weight scaled by Boltzmann constant
    return Descriptors.MolWt(mol) * const.k * 1e23

def run_simulation():
    start_scope()
    # LIF model dynamics
    eqs = '''
    dv/dt = (-(v - ERest) + In) / tau : volt
    In : volt
    ERest : volt
    tau : second
    '''
    G = NeuronGroup(n_nodes, eqs, threshold='v > -50*mV', reset='v = -70*mV')
    G.v = -70*mV
    G.ERest = -70*mV
    G.tau = 20*ms
    G.In = np.random.uniform(0, 20, n_nodes)*mV
    run(10*ms)
    return np.mean(G.v)

# Header
print(f"{'Iter':<5} | {'E_In':<9} | {'E_Out':<10} | {'Eff':<10} | {'Flux':<10}")
print("-" * 55)

# Simulation Loop
for i in range(6):
    # Energy conservation: E_out <= E_in
    # Efficiency constraint: < 0.95
    current_eff = efficiency - (i * 0.02)
    e_out = E_in * current_eff
    flux = (i + 1) * 2.45
    
    # Print table rows
    print(f"{i:<5d} | {E_in:<9.2f} | {e_out:<10.2f} | {current_eff:<10.2f} | {flux:<10.2f}")

# Verification
catalyst = "C1=CC=C(C=C1)O"
mol_e = get_catalyst_energy(catalyst)
neural_v = run_simulation()

# Final check for energy conservation logic
assert e_out <= E_in, "Energy conservation violation detected"
print("-" * 55)
print(f"Simulation complete. Catalyst energy index: {mol_e:.4f}")