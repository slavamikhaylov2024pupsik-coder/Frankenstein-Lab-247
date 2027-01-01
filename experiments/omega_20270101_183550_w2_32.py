import numpy as np
from brian2 import *
from rdkit import Chem

# Physics: Energy conservation check (E_out <= 0.95 * E_in)
def validate_energy(e_in, e_out):
    # Efficiency must be < 95%
    return e_out <= (e_in * 0.95)

# Spiking node simulation
def run_snn_sim(tau_val):
    start_scope()
    tau = tau_val * ms
    eqs = '''
    dv/dt = (-(v - volt_rest) + I) / tau : volt
    I : volt
    volt_rest : volt
    '''
    group = NeuronGroup(10, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='linear')
    group.v = -70*mV
    group.volt_rest = -70*mV
    group.I = 20*mV
    mon = SpikeMonitor(group)
    run(100*ms)
    return mon.num_spikes

# Numerical sweep table generation
# Header row
print(f"{'Tau_ms':<10} | {'Spikes':<10} | {'E_Out':<10} | {'Valid'}")
print("-" * 45)

# Data rows (6 rows total)
for tau_param in [5, 10, 15, 20, 25, 30]:
    spikes = run_snn_sim(tau_param)
    e_in = 1.0  # Joules
    e_out = 0.01 * spikes  # Joules per spike
    is_valid = validate_energy(e_in, e_out)
    
    # Format row
    print(f"{tau_param:<10} | {spikes:<10} | {e_out:<10.2f} | {is_valid}")

# Molecular SMILES for memory node
mol = Chem.MolFromSmiles('C1=CC=C(C=C1)N2C3=CC=CC=C3C(=N2)C4=CC=CC=C4')
print("-" * 45)
print(f"Molecular Node SMILES: {Chem.MolToSmiles(mol)}")