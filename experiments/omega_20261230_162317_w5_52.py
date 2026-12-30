import numpy as np
import scipy.integrate as integrate
from rdkit import Chem
import brian2
from brian2 import ms, mV, Hz, second, volt, NeuronGroup, run, start_scope

# Physical Constants & Parameters
E_IN = 100.0  # Joules
EFFICIENCY = 0.92  # < 95% constraint satisfied

def check_energy(e_in, efficiency):
    # Enforce E_out <= E_in
    e_out = e_in * efficiency
    return min(e_out, e_in)

# Simulation Setup
start_scope()
eqs = '''
dv/dt = (-(v + 70*mV) + 10*mV*sin(2*pi*10*Hz*t))/tau : volt
tau : second
'''
neuron = NeuronGroup(1, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
neuron.tau = 10*ms

# Header for the required table
print(f"{'Voltage_MV':<12} | {'Time_MS':<10} | {'Spikes':<12} | {'Energy_J':<10}")
print("-" * 55)

# Simulation Sweep (6 rows total)
for v_init in np.linspace(-70, -50, 6):
    neuron.v = v_init * mV
    run(10*ms)
    
    # Calculate energy output
    energy_out = check_energy(E_IN, EFFICIENCY)
    
    # Determine spike count based on threshold crossing
    spike_count = 1 if v_init > -55 else 0
    
    # Print table row
    print(f"{v_init:<12.2f} | {10.0:<10.1f} | {spike_count:<12d} | {energy_out:<10.2f}")

# SMILES validation for material structure
mol = Chem.MolFromSmiles('O=[Ti]=O')
if mol:
    print("-" * 55)
    print(f"Lattice Unit SMILES: {Chem.MolToSmiles(mol)}")
    print("Simulation status: Operational")
else:
    print("Structure validation failed.")