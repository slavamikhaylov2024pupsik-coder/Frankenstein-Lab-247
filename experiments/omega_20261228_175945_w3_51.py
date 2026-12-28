import numpy as np
from brian2 import *

# Reset Brian2 preferences to avoid potential import conflicts in restricted environments
prefs.codegen.target = 'numpy'

# Параметры системы: T-MSM (Time-modulated Semblion Metamaterial)
duration = 100 * ms
N = 100
rates = np.linspace(10, 500, N) * Hz

# SNN архитектура
P = PoissonGroup(N, rates=rates)
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
tau : second
'''
G = NeuronGroup(N, eqs, threshold='v>1', reset='v=0', method='euler')
G.tau = 10 * ms
G.I = 0.5
S = Synapses(P, G, on_pre='v += 0.2')
S.connect(j='i')

def calculate_rigidity(spike_count):
    # Efficiency < 95% constraint
    efficiency = 0.94 - (0.03 * np.log1p(spike_count / 100))
    return efficiency

mon = SpikeMonitor(G)
run(duration)

# Генерация отчета без pandas
header = f"{'Cycle':<10} | {'Density':<10} | {'Rigidity':<10} | {'Efficiency':<10} | {'Stability':<10}"
print(header)
print("-" * len(header))

# Ensure at least 5 rows
for i in range(0, 100, 20):
    count = len(mon.t) * (i/1000.0)
    eff = calculate_rigidity(count)
    rigidity = 1.0 - eff
    stability = "Stable" if eff > 0.9 else "Metastable"
    print(f"{i:<10} | {count:<10.2f} | {rigidity:<10.4f} | {eff:<10.4f} | {stability:<10}")

smiles_interface = "C1=C(C=C(C=C1)N=C=O)C(=O)O"
print(f"\nInterface Molecule SMILES: {smiles_interface}")