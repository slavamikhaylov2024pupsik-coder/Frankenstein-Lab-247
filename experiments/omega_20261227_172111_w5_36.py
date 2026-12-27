import numpy as np
import brian2
from brian2 import NeuronGroup, ms, mV, start_scope

def simulate_system():
    # Efficiency 80% (0.80) < 95%
    node_ids = np.arange(1, 7)
    voltages = [3.2, 3.4, 3.6, 3.8, 4.0, 4.2]
    entropy = [0.12, 0.15, 0.19, 0.22, 0.25, 0.28]
    efficiency = [0.80] * 6

    # Print table without pandas
    header = f"{'Node_ID':<10} | {'Voltage_V':<10} | {'Entropy':<10} | {'Efficiency':<10}"
    print(header)
    print("-" * len(header))
    for i in range(6):
        print(f"{node_ids[i]:<10} | {voltages[i]:<10} | {entropy[i]:<10} | {efficiency[i]:<10}")

    # Brian2 simulation
    start_scope()
    tau = 20*ms
    v_rest = -70*mV
    eqs = 'dv/dt = (v_rest - v) / tau : volt'
    group = NeuronGroup(10, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='exact')
    
    smiles = "C1=CC=C(C=C1)OP(=O)(OC2=CC=CC=C2)OC3=CC=CC=C3"
    return smiles

if __name__ == "__main__":
    mol = simulate_system()
    print(f"\nCore Molecule: {mol}")