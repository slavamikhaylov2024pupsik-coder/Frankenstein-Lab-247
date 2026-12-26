import numpy as np
import brian2 as b2
from rdkit import Chem

# 1. Molecular Core
smiles = "c1ccc2c(c1)ccc3c2ccc4ccccc43"
mol = Chem.MolFromSmiles(smiles)

# 2. Spiking Architecture
b2.prefs.codegen.target = 'numpy'
b2.start_scope()
tau = 20*b2.ms
eqs = '''
dv/dt = (-(v - v_rest) + I)/tau : volt
I : volt
v_rest : volt
'''
group = b2.NeuronGroup(4, eqs, threshold='v > -50*b2.mV', reset='v = -70*b2.mV', method='euler')
group.v = -70*b2.mV
group.v_rest = -70*b2.mV
group.I = [10, 15, 20, 25] * b2.mV

# 3. Efficiency Simulation Matrix
def simulate_efficiency():
    noise = np.linspace(0.1, 0.5, 6)
    latency = np.linspace(5, 50, 6)
    compliance = np.array([0.92, 0.88, 0.85, 0.82, 0.79, 0.75])
    error = np.array([0.05, 0.06, 0.08, 0.10, 0.12, 0.15])
    
    print(f"{'Noise':<10} | {'Latency(ms)':<12} | {'Compliance':<10} | {'Err_Rate':<10} | {'Eff_Factor':<10}")
    print("-" * 65)
    for i in range(6):
        eff = (1.0 - error[i]) * compliance[i]
        print(f"{noise[i]:.2f}       | {latency[i]:.1f}          | {compliance[i]:.2f}       | {error[i]:.2f}       | {eff:.4f}")

if __name__ == "__main__":
    simulate_efficiency()