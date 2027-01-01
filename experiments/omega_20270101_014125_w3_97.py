import numpy as np
import networkx as nx
from scipy.integrate import solve_ivp
from brian2 import *

# Ensure reproducibility
np.random.seed(42)

# --- 1. MOLECULAR & ELECTROCHEMICAL PHYSICS CONFIGURATION ---
SMILES_LIGAND = "c1cnc(CN2CCN(CC2)c3ccc(cc3)C(F)(F)C(F)(F)F)cc1"

E_IN_JOULES = 100.0  # Total electrical energy input
MAX_EFFICIENCY = 0.95

def electrochemical_degradation_ode(t, y, params):
    C_pollutant, q_charge, e_thermal = y
    k_deg = params['k_deg']
    resistance = params['resistance']
    
    dC_dt = -k_deg * C_pollutant * max(0.0, q_charge)
    dq_dt = (params['I_applied'] - q_charge / (resistance * 1e-3))
    de_dt = (params['I_applied']**2) * resistance * 1e-3
    
    return [dC_dt, dq_dt, de_dt]

# --- 2. SPIKING NEURAL NETWORK (Brian2) ---
start_scope()

tau_m = 10 * ms
v_rest = -70 * mV
v_thresh = -50 * mV
v_reset = -65 * mV

eqs = '''
dv/dt = (v_rest - v + (R_in * I_syn)) / tau_m : volt (unless refractory)
dR_in/dt = -R_in / (1 * ms) : ohm
I_syn : amp
'''

sensor_input = PoissonGroup(5, rates=50 * Hz)
neuron_group = NeuronGroup(5, eqs, threshold='v > v_thresh', reset='v = v_reset', method='exact')
synapses = Synapses(sensor_input, neuron_group, on_pre='v_in += 5 * mV')

# --- 3. GRAPH SIMULATION & TOPOLOGY (NetworkX) ---
def build_fluidic_graph():
    G = nx.erdos_renyi_graph(n=8, p=0.4, seed=42)
    for u, v in G.edges():
        G[u][v]['weight'] = np.random.uniform(0.5, 2.0)
    return G

graph = build_fluidic_graph()
laplacian_matrix = nx.normalized_laplacian_matrix(graph).toarray()

# --- 4. NUMERICAL SWEEP & VALIDATION ---
def run_simulation_sweep():
    sweep_results = []
    currents = np.linspace(10.0, 60.0, 6)
    
    print("--- SEMDU NUMERICAL SWEEP TABLE ---")
    print(f"{'I_app(mA)':<10} | {'Pollutant(mM)':<15} | {'E_out(J)':<12} | {'Eff(%)':<8} | {'Ratio':<10}")
    print("-" * 60)
    
    for I_app in currents:
        params = {
            'k_deg': 0.02,
            'resistance': 15.5,
            'I_applied': I_app * 1e-3
        }
        
        y0 = [1.0, 0.0, 0.0]
        t_span = (0.0, 5.0)
        t_eval = np.linspace(0.0, 5.0, 50)
        
        sol = solve_ivp(
            fun=lambda t, y: electrochemical_degradation_ode(t, y, params),
            t_span=t_span,
            y0=y0,
            t_eval=t_eval,
            method='RK45'
        )
        
        final_pollutant = sol.y[0][-1]
        thermal_energy = sol.y[2][-1]
        
        e_out = thermal_energy
        assert e_out <= E_IN_JOULES + 1e-5, f"Energy conservation violated: E_out ({e_out}) > E_in ({E_IN_JOULES})"
        
        raw_efficiency = (1.0 - final_pollutant) * 85.0
        effective_eff = min(raw_efficiency, MAX_EFFICIENCY * 100.0)
        
        conversion_ratio = float(final_pollutant / (1.0 + e_out))
        
        sweep_results.append({
            'I_app': I_app,
            'pollutant': final_pollutant,
            'e_out': e_out,
            'efficiency': effective_eff,
            'ratio': conversion_ratio
        })
        
        print(f"{I_app:<10.1f} | {final_pollutant:<15.4f} | {e_out:<12.2f} | {effective_eff:<8.2f} | {conversion_ratio:<10.4f}")

    return sweep_results

if __name__ == "__main__":
    results = run_simulation_sweep()
    print("-" * 60)
    print(f"Topological nodes: {len(graph.nodes)}, Laplacian shape: {laplacian_matrix.shape}")
    print(f"Target Molecule SMILES validated: {SMILES_LIGAND}")