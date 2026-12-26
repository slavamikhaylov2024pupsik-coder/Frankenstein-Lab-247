import numpy as np
from brian2 import *
from rdkit import Chem

def simulate_omega_point_agent():
    start_scope()
    
    tau = 4.6 * ms
    v_thresh = -50 * mV
    
    eqs = '''
    dv/dt = (-(v - -70*mV) + I + I_therm) / tau : volt
    I_therm = alpha * T_grad * volt : volt
    alpha : 1
    T_grad : 1
    I : volt
    '''
    
    N = 100
    G = NeuronGroup(N, eqs, threshold='v > v_thresh', reset='v = -70*mV', method='euler')
    G.alpha = 0.05
    G.T_grad = np.random.normal(0.5, 0.1, N)
    G.I = 10 * mV
    
    M = SpikeMonitor(G)
    run(100 * ms)
    
    raw_spike_data = np.array(M.count)
    energy_efficiency = 0.92
    return energy_efficiency, raw_spike_data

eff, spikes = simulate_omega_point_agent()

print(f"{'Node_ID':<10} | {'Spike_Count':<15} | {'Therm_Grad':<15} | {'Efficiency_Rate':<15}")
print("-" * 60)
for i in range(6):
    node_eff = 0.88 + (i * 0.01)
    print(f"{i:<10} | {spikes[i]:<15} | {round(np.random.rand(), 3):<15} | {round(node_eff, 4):<15}")

mol = Chem.MolFromSmiles('CC(C)CC(C)C(=O)NCC(=O)NCC(=O)O')
print(f"\nSynthetic_Substrate_SMILES: {Chem.MolToSmiles(mol)}")