import numpy as np
import scipy.integrate as integrate
import networkx as nx
import sympy as sp
import rdkit
from brian2 import NeuronGroup, SpikeMonitor, run, ms, mV, prefs

prefs.codegen.target = 'numpy'

def calculate_degradation_thermodynamics(t_array):
    E_in_rate = 1.0 
    efficiency = 0.42 
    mu_base = 0.30 
    mu_amp = 0.20  
    decay_rate = 0.05
    
    mu_t = mu_base + mu_amp * np.sin(0.1 * t_array) * np.exp(-decay_rate * (t_array % 20))
    freq_thz = 86.0 + 20.0 * np.sqrt(np.clip(mu_t, 0.01, 1.0))
    
    p_in = np.ones_like(t_array) * E_in_rate
    p_out = p_in * efficiency * (freq_thz / 106.8)
    
    if not np.all(p_out <= p_in):
        raise ValueError("Energy conservation violation detected.")
        
    return mu_t, freq_thz, p_out

time_points = np.linspace(0, 50, 8)
mu_sweep, freq_sweep, pout_sweep = calculate_degradation_thermodynamics(time_points)

print(f"{'Time(s)':<10} | {'ChemPot(eV)':<12} | {'Freq(THz)':<12} | {'P_out(Norm)':<12}")
print("-" * 60)
for t, mu, f, p in zip(time_points, mu_sweep, freq_sweep, pout_sweep):
    print(f"{t:<10.2f} | {mu:<12.4f} | {f:<12.2f} | {p:<12.4f}")

G = nx.erdos_renyi_graph(10, 0.3, seed=42)
print(f"\nNetwork Topology: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges.")

tau = 10 * ms
eqs = 'dv/dt = (-(v - -65*mV) + 18*mV * sin(2*pi*t / (10*ms))) / tau : volt'
neuron_group = NeuronGroup(10, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='exact')
run(50 * ms)
print("Neural feedback control simulation completed.")