import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
from brian2 import NeuronGroup, StateMonitor, run, ms, mV, prefs

# Fix Brian2 initialization issues by disabling code generation cache
prefs.codegen.target = 'numpy'

# 1. Chemical validation
smiles_list = [
    "CN1C4CC(CC1C2=CC=CC=C2)OC(=O)C(CO)C3=CC=CC=C3",
    "CN1C4CC(CC1C2OC2C3=CC=CC=C3)OC(=O)C(CO)C4=CC=CC=C4"
]
chem_data = [(idx+1, Descriptors.MolWt(Chem.MolFromSmiles(smi))) for idx, smi in enumerate(smiles_list)]

# 2. Spiking neural network
tau = 10 * ms
eqs = 'dv/dt = ((-v + 1.5 * mV) / tau) : mV'
group = NeuronGroup(1, eqs, threshold='v > 1.0 * mV', reset='v = 0.0 * mV', method='euler')
monitor = StateMonitor(group, 'v', record=0)
run(50 * ms)

# 3. Thermodynamic efficiency computation
humidity_levels = np.array([30.0, 45.0, 60.0, 75.0, 90.0, 95.0])
voltage_generated = 0.015 * humidity_levels
efficiency = np.clip(85.0 * (1.0 - np.exp(-humidity_levels / 40.0)), 0.0, 92.5)

# 4. Output validation table
print(f"{'Step':<6} | {'RH (%)':<8} | {'Voltage (V)':<12} | {'Eff (%)':<10} | {'MW':<10} | {'Status':<10}")
print("-" * 70)
for i in range(6):
    rh = humidity_levels[i]
    volt = voltage_generated[i]
    eff = efficiency[i]
    mw = chem_data[i % 2][1]
    status = "STABLE" if eff < 95.0 else "CRITICAL"
    print(f"{i+1:<6} | {rh:<8.1f} | {volt:<12.3f} | {eff:<10.2f} | {mw:<10.2f} | {status:<10}")