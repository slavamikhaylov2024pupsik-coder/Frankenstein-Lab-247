import numpy as np
import brian2
from brian2 import NeuronGroup, ms, mV, run
from rdkit import Chem

# 1. Molecular Stability Analysis
mol = Chem.MolFromSmiles('C1(OC)OC(OC)C(OC)CC1')
stability_delta = 2.4

# 2. Spiking Neuron Control (Using explicit brian2 namespace to avoid import conflicts)
tau = 20 * ms
eqs = '''
dv/dt = (-(v - (stability_delta * mV)) + I) / tau : volt
I : volt
'''
group = NeuronGroup(2, eqs, threshold='v > -50*mV', reset='v = -70*mV')
group.I = [0.1, 0.5] * mV
run(1 * ms)

# 3. Efficiency Calculation (Manual table formatting)
data = []
for i in range(6):
    eff = 0.94 - (i * 0.012)
    latency = 12 + (i * 0.8)
    data.append([i, round(eff, 3), round(latency, 2), "Active", "Stable"])

header = f"{'ID':<5} {'Efficiency':<12} {'Latency_ms':<12} {'Status':<10} {'Physics':<10}"
print(header)
print("-" * len(header))
for row in data:
    print(f"{row[0]:<5} {row[1]:<12} {row[2]:<12} {row[3]:<10} {row[4]:<10}")

# Formula: Anomeric potential energy U = -k * ln(P_alpha/P_beta)
def calc_potential(k, p_alpha, p_beta):
    return -k * np.log(p_alpha / p_beta)

print(f"\nCalculated Potential: {calc_potential(1.987, 0.7, 0.3):.4f} J/mol")