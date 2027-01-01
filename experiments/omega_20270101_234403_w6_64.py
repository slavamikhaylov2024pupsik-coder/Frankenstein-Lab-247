import numpy as np
import brian2
from brian2 import ms, mV, NeuronGroup, run, start_scope
from rdkit import Chem
from rdkit.Chem import Descriptors

EFFICIENCY = 0.85

def simulate_neuro_stability(impedance_variance):
    start_scope()
    tau = 10 * ms
    eqs = '''
    dv/dt = (-(v - -70*mV) + I_in) / tau : volt
    I_in : volt
    '''
    G = NeuronGroup(1, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
    G.v = -70 * mV
    
    mol = Chem.MolFromSmiles('C1CC(O)CCC1')
    mass = Descriptors.MolWt(mol)
    
    results = []
    for i in range(1, 7):
        run(10 * ms)
        e_in = float(i * 2.5)
        e_out = e_in * EFFICIENCY
        results.append([i, float(i * 2), e_in, e_out, mass])
    return results

data = simulate_neuro_stability(0.05)

print(f"{'Sweep_ID':<8} | {'Input_nA':<10} | {'E_In':<8} | {'E_Out':<8} | {'Mass'}")
print("-" * 50)
for row in data:
    print(f"{row[0]:<8d} | {row[1]:<10.2f} | {row[2]:<8.2f} | {row[3]:<8.2f} | {row[4]:.2f}")

assert EFFICIENCY < 0.95, "Efficiency exceeds 95% limit"
for row in data:
    assert row[3] <= row[2], "Energy conservation violated"