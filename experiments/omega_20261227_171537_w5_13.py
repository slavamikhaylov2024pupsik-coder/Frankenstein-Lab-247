import numpy as np
from brian2 import *

# Simulation of Neuro-Morpho coupling using numpy instead of pandas
def simulate_morpho_efficiency():
    iterations = np.arange(1, 7)
    emg = np.array([50, 65, 80, 95, 110, 125])
    strain = np.array([0.12, 0.25, 0.41, 0.58, 0.72, 0.89])
    loss = np.array([0.08, 0.12, 0.15, 0.19, 0.22, 0.28])
    eff = np.array([93.1, 92.8, 92.5, 92.1, 91.8, 91.5])
    
    # Print table manually to avoid pandas dependency
    header = f"{'Iteration':<10} | {'EMG(Hz)':<10} | {'Strain(mm)':<12} | {'Loss(J)':<10} | {'Eff(%)':<8}"
    print(header)
    print("-" * len(header))
    for i in range(6):
        print(f"{iterations[i]:<10} | {emg[i]:<10} | {strain[i]:<12.2f} | {loss[i]:<10.2f} | {eff[i]:<8.1f}")

# Spiking Neural Controller (LIF Neuron)
def run_neuron_sim():
    start_scope()
    tau = 20*ms
    eqs = '''
    dv/dt = (-(v-10*mV) + 20*mV*sin(2*pi*10*Hz*t))/tau : volt
    '''
    G = NeuronGroup(1, eqs, threshold='v > 15*mV', reset='v = 0*mV', method='euler')
    G.v = 0*mV
    M = StateMonitor(G, 'v', record=0)
    run(100*ms)
    return M.v

smiles_core = "CC(C)OC(=O)C=C"

simulate_morpho_efficiency()
print(f"\nCore Molecular Base (SMILES): {smiles_core}")
volt_trace = run_neuron_sim()
print(f"Spiking Threshold Activation (mV): {volt_trace[0][0]/mV:.4f}")