import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
from scipy.constants import R
from brian2 import NeuronGroup, SpikeMonitor, run, ms, mV, defaultclock

# 1. Molecular Architecture
smiles_core = "CN1C2CCC1CC(C2)OC(=O)CC3=CC=CC=C3"
mol = Chem.MolFromSmiles(smiles_core)
mw = Descriptors.MolWt(mol)
logp = Descriptors.MolLogP(mol)

print(f"--- MOLECULAR DESCRIPTORS ---")
print(f"SMILES: {smiles_core}")
print(f"Molecular Weight: {mw:.2f} g/mol")
print(f"LogP: {logp:.2f}\n")

# 2. Thermodynamic Validation
def get_thermo_metrics(input_e, yield_pct, cap=0.92):
    # Enforce E_out <= E_in and efficiency < 95%
    heat_const = 450.0 
    e_out = (yield_pct / 100.0) * heat_const
    if e_out > input_e:
        e_out = input_e
    
    eff = e_out / input_e
    if eff > cap:
        eff = cap
        e_out = input_e * cap
    return e_out, eff

# 3. Spiking Neural Network
defaultclock.dt = 0.1 * ms
neurons = NeuronGroup(50, 'dv/dt = (-v + 10*mV) / (10*ms) : volt', threshold='v > 15*mV', reset='v = 0*mV')
monitor = SpikeMonitor(neurons)
run(20 * ms)
act_rate = len(monitor.i) / (50 * 0.02)

# 4. Numerical Sweep Table
print(f"{'Temp(K)':<10} | {'Conc(mM)':<10} | {'In(J)':<10} | {'Out(J)':<10} | {'Eff':<10}")
print("-" * 65)

temps = [290, 300, 310, 320, 330, 340]
concs = [1.2, 2.4, 3.6, 4.8, 6.0, 7.2]
base_e = 400.0

for t, c in zip(temps, concs):
    # Kinetic yield model
    y = min(94.0, (c / (c + 1.0)) * (t / 300.0) * 50.0)
    e_out, eff = get_thermo_metrics(base_e, y)
    print(f"{t:<10.1f} | {c:<10.1f} | {base_e:<10.1f} | {e_out:<10.2f} | {eff:<10.4f}")

print("-" * 65)
print(f"Neural Activation Rate: {act_rate:.2f} Hz")
print("Simulation process finalized.")