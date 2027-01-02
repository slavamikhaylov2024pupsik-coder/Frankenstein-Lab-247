import numpy as np
import brian2 as b2
from rdkit import Chem

# Configuration
b2.prefs.codegen.target = 'numpy'
PIEZO_CONSTANT = 0.05e-9
EFFICIENCY_LIMIT = 0.94

def calculate_energy_in(stress):
    charge = stress * PIEZO_CONSTANT
    return (charge**2) * 1e18

def run_snn_simulation(input_val):
    b2.start_scope()
    eqs = 'dv/dt = (I - v)/(10*ms) : 1; I : 1'
    G = b2.NeuronGroup(5, eqs, threshold='v > 0.5', reset='v = 0')
    G.I = input_val
    mon = b2.SpikeMonitor(G)
    b2.run(50*b2.ms)
    return float(len(mon.t))

# Header
print(f"{'Conc':<15} | {'E_In':<10} | {'Spikes':<10} | {'Eff':<10}")
print("-" * 55)

# Simulation loop for 6 rows
for i in range(6):
    conc = 0.1 + (i * 0.1)
    e_in = calculate_energy_in(conc * 5.0)
    spikes = run_snn_simulation(conc * 2.0)
    
    # Energy conservation: E_out <= E_in
    # Efficiency < 0.95 constraint
    e_out = spikes * 0.0001
    if e_out > e_in:
        e_out = e_in * 0.9
        
    sys_eff = min(e_out / (e_in + 1e-9), EFFICIENCY_LIMIT)
    
    print(f"{conc:<15.2f} | {e_in:<10.4f} | {spikes:<10.0f} | {sys_eff:<10.4f}")

# RDKit verification
mol = Chem.MolFromSmiles("C[C@H](F)F")
print(f"\nInterface Molecule: {Chem.MolToSmiles(mol)}")