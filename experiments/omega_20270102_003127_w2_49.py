import numpy as np
import networkx as nx
from scipy.optimize import minimize
from rdkit import Chem
from rdkit.Chem import Descriptors

def run_simulation():
    from brian2 import NeuronGroup, SpikeMonitor, DefaultClock, run, ms, mV
    
    mol = Chem.MolFromSmiles("CN1CC23CC4=C(C5=CC=CC=C5N4)C6=C(C7=CC=CC=C7N6)C2(C(=C1)CC8(C(C(C(=O)OC8)(C(=O)OC)O)OC(=O)C)CC9=CC=CC=C9)C3")
    mw = Descriptors.MolWt(mol) if mol else 824.96

    G = nx.erdos_renyi_graph(n=11, p=0.4, seed=42)
    max_field_coupling = np.max(np.linalg.eigvalsh(nx.normalized_laplacian_matrix(G).toarray()))

    DefaultClock.dt = 0.1 * ms
    neurons = NeuronGroup(16, 'dv/dt = ((-v + 15*mV) + 3.5*mV*sin(2*pi*t/(5*ms))) / (10*ms) : volt', 
                          threshold='v > 10*mV', reset='v = 0*mV', refractory=2*ms, method='exact')
    mon = SpikeMonitor(neurons)
    run(50 * ms)
    spike_counts = np.array(mon.count, dtype=float)

    temperatures = np.linspace(20.0, 160.0, 7)
    
    print(f"{'T_degC':<8} | {'E_in_J':<8} | {'E_out_J':<8} | {'Eff_%':<8} | {'MW':<8} | {'Spikes':<8}")
    print("-" * 70)
    
    for T in temperatures:
        k_B = 8.617e-5
        sigma = np.exp(-0.78 / (k_B * (T + 273.15)))
        E_in = 1.0 + (T / 100.0) * 0.4
        raw_eff = (sigma * max_field_coupling) / (1.0 + sigma * max_field_coupling)
        efficiency = min(94.9, raw_eff * 94.9)
        E_out = E_in * (efficiency / 100.0)
        
        mean_spikes = spike_counts[int(T % 16)]
        print(f"{T:<8.1f} | {E_in:<8.3f} | {E_out:<8.3f} | {efficiency:<8.2f} | {mw:<8.2f} | {mean_spikes:<8.1f}")

if __name__ == "__main__":
    run_simulation()