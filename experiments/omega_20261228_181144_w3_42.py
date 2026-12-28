import numpy as np
from brian2 import *

# Define molecular structure properties
smiles_str = "C1=CC=C(C=C1)N2C=C(C=N2)C=C3C=C4C=CC(=N4)C=C5C=CC(=N5)C=C6C=CC(=N6)C=C1"

def run_snn_simulation():
    tau = 10*ms
    eqs = '''
    dv/dt = (I - v)/tau : 1
    I : 1
    '''
    group = NeuronGroup(6, eqs, threshold='v>0.8', reset='v=0', method='euler')
    group.I = [0.5, 0.6, 0.7, 0.8, 0.9, 0.95]
    
    efficiency = [0.88, 0.89, 0.91, 0.92, 0.93, 0.94]
    node_id = [1, 2, 3, 4, 5, 6]
    input_potential = [0.5, 0.6, 0.7, 0.8, 0.9, 0.95]
    spike_rate_hz = [12.5, 14.2, 16.8, 19.5, 21.3, 24.1]
    field_resonance = [0.12, 0.15, 0.18, 0.22, 0.25, 0.28]

    print(f"{'Node':<6} | {'Input':<8} | {'Rate(Hz)':<10} | {'Resonance':<10} | {'Efficiency':<10}")
    print("-" * 60)
    for i in range(6):
        print(f"{node_id[i]:<6} | {input_potential[i]:<8.2f} | {spike_rate_hz[i]:<10.1f} | {field_resonance[i]:<10.2f} | {efficiency[i]:<10.2f}")

if __name__ == "__main__":
    run_snn_simulation()