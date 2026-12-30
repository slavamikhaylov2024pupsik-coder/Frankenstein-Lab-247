import numpy as np
from brian2 import *
from rdkit import Chem

# SMILES for Huperzine A (core modulator)
huperzine_a = "C[C@]12C=CC(=O)CC1CC3=C(C2)C(=CN3)C"

def simulate_system(iterations=6):
    # Physics: E_out = E_in * efficiency * (1 - entropy_loss)
    # Entropy dump simulated as reduction in system stability
    efficiency = 0.94
    in_power = np.linspace(10, 100, iterations)
    out_power = in_power * efficiency * 0.95 
    
    # Spiking Neural Network (Brian2)
    start_scope()
    tau = 10*ms
    eqs = '''
    dv/dt = (-(v-v_rest) + I)/tau : volt
    v_rest : volt
    I : volt
    '''
    group = NeuronGroup(2, eqs, threshold='v > -50*mV', reset='v = -70*mV')
    group.v_rest = -70*mV
    group.I = [15, 20]*mV
    
    print("Sweep Table: Input Energy | Output Energy | Entropy Dumped | System Integrity")
    print("-" * 65)
    
    for i in range(iterations):
        entropy = in_power[i] * 0.05
        integrity = 1.0 - (entropy / (in_power[i] + 1e-9))
        print(f"{in_power[i]:11.2f} | {out_power[i]:13.2f} | {entropy:14.2f} | {integrity:16.4f}")

    return huperzine_a

molecule = simulate_system()
print(f"\nCore Molecule SMILES (Huperzine A): {molecule}")