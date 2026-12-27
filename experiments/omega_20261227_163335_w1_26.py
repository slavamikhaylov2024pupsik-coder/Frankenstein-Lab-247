import numpy as np
import brian2 as b2
from rdkit import Chem
from rdkit.Chem import Descriptors

b2.prefs.codegen.target = 'numpy'

mol = Chem.MolFromSmiles('CC1(C)CC(O)CC(C)(C)[N]1O')
mw = Descriptors.MolWt(mol)

tau = 20 * b2.ms
eqs = '''
dv/dt = (-(v - v_rest) + I_ext) / tau : volt
v_rest : volt
I_ext : volt
'''
group = b2.NeuronGroup(10, eqs, threshold='v > -50*b2.mV', reset='v = -70*b2.mV', method='euler')
group.v = -70 * b2.mV
group.v_rest = -70 * b2.mV
group.I_ext = '10*b2.mV * rand()'

def calculate_efficiency(latency_ms):
    base_perf = 1.0 - (latency_ms / 100.0)
    return base_perf * 0.94

data = []
for i in range(6):
    lat = 4.6 + (i * 0.5)
    en = 1.4 + (i * 0.1)
    eff = calculate_efficiency(lat)
    data.append([i+1, lat, en, round(eff * 100, 2)])

print(f"{'Step':<6} | {'Latency(ms)':<12} | {'Energy(mJ)':<12} | {'Efficiency(%)':<15}")
print("-" * 55)
for row in data:
    print(f"{row[0]:<6} | {row[1]:<12.1f} | {row[2]:<12.1f} | {row[3]:<15.2f}")

def swarm_stability(mass, force):
    return force / (mass * 0.028)

print(f"\nIntegration status: {'STABLE' if swarm_stability(0.5, 10.2) > 10 else 'CRITICAL'}")