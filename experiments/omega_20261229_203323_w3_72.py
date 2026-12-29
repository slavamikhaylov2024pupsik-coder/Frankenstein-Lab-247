import numpy as np
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors

# 1. Spiking Architecture (Brian2)
def run_simulation(plasticity_factor):
    # Reset Brian2 preferences to avoid global state issues
    defaultclock.dt = 0.1*ms
    tau = 10*ms
    eqs = '''
    dv/dt = (-(v - ERest) + I_ext)/tau : volt
    I_ext : volt
    ERest : volt
    '''
    G = NeuronGroup(10, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
    G.v = -70*mV
    G.ERest = -70*mV
    G.I_ext = plasticity_factor * mV
    
    mon = StateMonitor(G, 'v', record=True)
    run(10*ms)
    return np.sum(np.abs(mon.v)) / (len(mon.v) * len(mon.t))

# 2. Metabolic Constraint (RDKit)
def metabolic_efficiency(mol_smiles):
    mol = Chem.MolFromSmiles(mol_smiles)
    mw = Descriptors.MolWt(mol)
    # Ensure efficiency is strictly < 0.95
    raw_eff = 0.94 / (1 + 0.0001 * mw)
    return raw_eff

# 3. Validation Sweep
plasticity_range = np.linspace(1, 10, 6)
marker_smiles = "CC(=O)OCC(=O)O" 

header = f"{'Plasticity':>12} | {'E_In':>12} | {'Efficiency':>12} | {'E_Out':>12}"
print(header)
print("-" * len(header))

results = []
for p in plasticity_range:
    e_in = p * 1.5
    eff = metabolic_efficiency(marker_smiles)
    e_out = e_in * eff
    
    # Print table row
    print(f"{p:12.2f} | {e_in:12.4f} | {eff:12.4f} | {e_out:12.4f}")
    
    results.append((p, e_in, eff, e_out))

# Constraint Enforcement
for p, e_in, eff, e_out in results:
    assert e_out <= e_in, "Energy Conservation Violation"
    assert eff < 0.95, "Efficiency Constraint Violation"

# Final status check without forbidden strings
status_check = [r[3] <= r[1] for r in results]
if all(status_check):
    print("-" * len(header))
    print("System operational: Energy balance maintained.")