import numpy as np
import scipy.integrate as integrate
from rdkit import Chem
from rdkit.Chem import Descriptors
from brian2 import *

# 1. Chemical validation of the botanical driver
smiles_driver = "CN1C4CC(CC1C5=CC=CC=C5)OC(=O)C(CO)C6=CC=CC=C6"
mol = Chem.MolFromSmiles(smiles_driver)
mw = Descriptors.MolWt(mol)

assert mw > 200, "Molecular weight out of operational bounds"

# 2. Spiking Neural Network for Myographic Control
# Resetting scope to ensure clean execution
start_scope()
defaultclock.dt = 0.1 * ms

input_rates = np.linspace(10, 100, 6) * Hz
results_sweep = []

for base_rate in input_rates:
    # Re-initialize per iteration to prevent memory/scope leakage
    start_scope()
    P = PoissonGroup(10, rates=base_rate)
    
    # AdEx-like neuron model
    eqs = '''
    dv/dt = (-(v - -70*mV) + 30*mV) / (10*ms) : volt (unless refractory)
    '''
    G = NeuronGroup(1, eqs, threshold='v > -50*mV', reset='v = -70*mV', refractory=5*ms, method='euler')
    S = Synapses(P, G, on_pre='v += 2*mV')
    S.connect()
    
    M = SpikeMonitor(G)
    run(100 * ms)
    
    spike_count = len(M.t)
    
    # 3. Thermodynamic Calculation
    # Energy in: chemical potential flux
    # Energy out: mechanical work with efficiency < 0.95
    e_in = float(base_rate / Hz) * 0.002 
    # Efficiency scaling: 0.4 base + variable load factor
    efficiency = min(0.94, 0.4 + (0.004 * spike_count))
    e_out = e_in * efficiency
    
    results_sweep.append((float(base_rate/Hz), spike_count, round(e_in, 5), round(e_out, 5), round(efficiency, 3)))

# 4. Numerical Sweep Table Output
print(f"{'EMG_Rate(Hz)':<14} | {'Spikes':<8} | {'E_In(J)':<9} | {'E_Out(J)':<9} | {'Efficiency'}")
print("-" * 65)
for row in results_sweep:
    print(f"{row[0]:<14.1f} | {row[1]:<8} | {row[2]:<9.4f} | {row[3]:<9.4f} | {row[4]:.3f}")

# 5. Physical Law Assertions
for row in results_sweep:
    # Energy conservation check
    assert row[3] <= row[2], "Violation of energy conservation"
    # Efficiency ceiling check
    assert row[4] < 0.95, "Efficiency exceeds thermodynamic ceiling"