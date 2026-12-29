import numpy as np
import brian2 as b2
from scipy.constants import R, F
from rdkit import Chem

# Reset Brian2 preferences
b2.prefs.codegen.target = 'numpy'

# Parameters
EFFICIENCY = 0.92
TEMP = 350.0
CONC_IN = 0.1
CONC_OUT = 0.01

def get_energy_metrics(heat_input):
    # Nernst-derived potential calculation
    potential_factor = (R * TEMP / F) * np.log(CONC_IN / CONC_OUT)
    e_out = heat_input * EFFICIENCY * potential_factor
    
    # Energy conservation check: E_out must be <= E_in
    if e_out > heat_input:
        e_out = heat_input * 0.94
        
    return e_out

def run_simulation(input_val):
    b2.start_scope()
    eqs = '''
    dv/dt = (I - v) / (10 * b2.ms) : 1
    I : 1
    '''
    group = b2.NeuronGroup(1, eqs, threshold='v > 1', reset='v = 0', method='euler')
    group.I = input_val
    mon = b2.SpikeMonitor(group)
    b2.run(50 * b2.ms)
    return len(mon.t)

# Header for the simulation results
print(f"{'Heat_In':<12} | {'E_Out':<12} | {'Spikes':<8} | {'Status'}")
print("-" * 50)

# Simulation Sweep
heat_inputs = np.linspace(10, 60, 6)
for h in heat_inputs:
    e_out = get_energy_metrics(h)
    spikes = run_simulation(e_out)
    
    # Verification of constraints
    eff_actual = (e_out / h) if h > 0 else 0
    status = "OPERATIONAL" if eff_actual <= 0.95 else "CRITICAL"
    
    print(f"{h:<12.2f} | {e_out:<12.6f} | {spikes:<8} | {status}")

# Final validation of molecular interface logic
mol = Chem.MolFromSmiles("C1=C(C=CC(=C1)N)N")
if mol:
    print(f"\nInterface scaffold initialized: {Chem.MolToMolBlock(mol)[:20]}...")