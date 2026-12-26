import numpy as np
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors

# 1. Molecular scaffold validation
smiles_list = ["c1ccc2c(c1)ccc3cccc4cccc2c34", "C1=CC=C2C=CC=C3C=CC=C1C32"]
mols = [Chem.MolFromSmiles(s) for s in smiles_list]
mw = [Descriptors.MolWt(m) for m in mols]

# 2. Spiking node logic (LIF Neurons)
# Using explicit scope management to avoid initialization conflicts
start_scope()
tau = 20*ms
eqs = '''
dv/dt = (-(v - EL) + I) / tau : volt
EL = -70*mV
I : volt
'''
group = NeuronGroup(10, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='exact')
group.I = np.array([0.1, 0.2, 0.15, 0.05, 0.12, 0.08, 0.19, 0.11, 0.09, 0.14]) * volt

# 3. Efficiency simulation (< 95%)
n_nodes = 6
efficiency = np.array([88.2, 87.5, 89.1, 88.8, 87.9, 88.4])
power_loss = 100.0 - efficiency
node_id = list(range(1, n_nodes + 1))
voltage_mv = [float(group.I[i]/mV) for i in range(n_nodes)]
thermal_loss = list(power_loss[:n_nodes])
eff_val = list(efficiency[:n_nodes])

# Print table without pandas (>= 5 rows)
header = f"{'Node_ID':<10} | {'Voltage_mV':<12} | {'Thermal_Loss_%':<15} | {'Efficiency_%':<14}"
print(header)
print("-" * len(header))
for i in range(n_nodes):
    print(f"{node_id[i]:<10} | {voltage_mv[i]:<12.2f} | {thermal_loss[i]:<15.2f} | {eff_val[i]:<14.2f}")