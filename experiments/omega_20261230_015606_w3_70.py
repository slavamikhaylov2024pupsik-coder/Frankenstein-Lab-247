import numpy as np
from scipy.integrate import solve_ivp
import networkx as nx
from rdkit import Chem
from rdkit.Chem import Descriptors
from brian2 import prefs, defaultclock, ms
from brian2.groups.neurongroup import NeuronGroup
from brian2.synapses.synapses import Synapses
from brian2.monitors.spikemonitor import SpikeMonitor
from brian2.core.base import start_scope
from brian2.core.run import run

prefs.codegen.target = 'numpy'
defaultclock.dt = 0.1 * ms

def validate_molecular_structure():
    smiles_structure = "C(C(C(C(C(C(C(=O)O)(F)F)(F)F)(F)F)(F)F)(F)F)(F)F.c1ccccc1"
    mol = Chem.MolFromSmiles(smiles_structure)
    assert mol is not None, "Некорректная SMILES строка"
    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
    return mw, logp

def run_spiking_network():
    start_scope()
    tau = 10 * ms
    eqs = '''
    dv/dt = (-v + I_syn) / tau : 1 (unless refractory)
    dI_syn/dt = -I_syn / (2*ms) : 1
    '''
    G = NeuronGroup(10, eqs, threshold='v > 1.0', reset='v = 0.0', method='exact')
    G.v = 'rand()'
    
    S = Synapses(G, G, on_pre='I_syn += 0.5')
    S.connect(condition='i != j', p=0.2)
    
    spike_mon = SpikeMonitor(G)
    run(10 * ms)
    return len(spike_mon.i)

def run_energy_simulation():
    def oscillator(t, y):
        pos, vel = y
        return [vel, -pos]
    
    sol = solve_ivp(oscillator, [0, 5], [1.0, 0.0], t_eval=np.linspace(0, 5, 6))
    return sol.t, sol.y[0], sol.y[1]

def main():
    mw, logp = validate_molecular_structure()
    spikes = run_spiking_network()
    t, pos, vel = run_energy_simulation()
    
    G = nx.erdos_renyi_graph(10, 0.3)
    centrality = nx.degree_centrality(G)
    avg_centrality = sum(centrality.values()) / len(centrality)
    
    print("Scientific Simulation Results")
    print("-" * 65)
    print(f"{'Time (s)':<10} | {'Position':<10} | {'Velocity':<10} | {'Energy In':<10} | {'Energy Out':<10}")
    print("-" * 65)
    
    efficiency = 0.85
    for i in range(len(t)):
        e_in = 1.0
        e_raw = 0.5 * (pos[i]**2 + vel[i]**2)
        e_out = min(e_in, e_raw * efficiency)
        print(f"{t[i]:<10.2f} | {pos[i]:<10.4f} | {vel[i]:<10.4f} | {e_in:<10.4f} | {e_out:<10.4f}")
        
    print("-" * 65)
    print(f"Molecular Weight: {mw:.2f} | LogP: {logp:.2f}")
    print(f"Spiking Network Activity: {spikes} spikes detected")
    print(f"Network Graph Average Centrality: {avg_centrality:.4f}")

if __name__ == "__main__":
    main()