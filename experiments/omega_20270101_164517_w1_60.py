import numpy as np
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors

# Core Mechanism: Adsorption-Modulated Spike Threshold
def simulate_apf():
    # Constants
    duration = 100 * ms
    dt = 0.1 * ms
    tau = 10 * ms
    
    # Molecule: PFOA representation
    pfoa = Chem.MolFromSmiles('OC(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F')
    mw = Descriptors.MolWt(pfoa)
    
    # Spiking model setup
    eqs = '''
    dv/dt = (-(v - v_rest) + I_in - alpha * C_ads) / tau : 1
    dC_ads/dt = -k * C_ads : 1
    v_rest : 1
    alpha : 1
    k : 1
    I_in : 1
    '''
    
    G = NeuronGroup(6, eqs, threshold='v > 1', reset='v = 0; C_ads += 0.5', method='euler')
    G.v = 0
    G.v_rest = 0
    G.alpha = np.linspace(0.1, 0.6, 6)
    G.k = 0.05
    G.I_in = 1.2
    
    M = StateMonitor(G, ('v', 'C_ads'), record=True)
    run(duration)
    
    # Numerical Sweep Table
    print(f"{'Neuron':<8} | {'Alpha':<8} | {'Mean_V':<10} | {'End_C_ads':<10} | {'Spikes':<8} | {'Efficiency':<10}")
    print("-" * 65)
    for i in range(6):
        spike_count = len(M.v[i][M.v[i] > 0.9])
        eff = min(0.94, (spike_count / 1000) * (mw / 1000))
        print(f"{i:<8} | {G.alpha[i]:.2f}     | {np.mean(M.v[i]):.4f}     | {M.C_ads[i][-1]:.4f}     | {spike_count:<8} | {eff:.4f}")

if __name__ == "__main__":
    simulate_apf()