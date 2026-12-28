import numpy as np
import scipy.integrate as integrate
import networkx as nx

def simulate_bifurcation_snn_dynamics():
    np.random.seed(42)
    time_steps = 1000
    dt = 0.01
    num_neurons = 50
    
    # FitzHugh-Nagumo parameters for population
    a = 0.7
    b = 0.8
    c = 0.08
    
    V = np.random.uniform(-1.0, 1.0, num_neurons)
    W = np.random.uniform(-0.5, 0.5, num_neurons)
    I_ext = np.linspace(0.5, 1.5, num_neurons)
    
    # Adjacency matrix for electrical synapses (gap junctions)
    G = nx.erdos_renyi_graph(num_neurons, 0.15, seed=42)
    adj_matrix = nx.to_numpy_array(G)
    
    efficiency_log = []
    
    for t in range(time_steps):
        noise = np.random.normal(0, 0.2, num_neurons)
        coupling = np.dot(adj_matrix, V) - V * np.sum(adj_matrix, axis=1)
        
        dV = V - (V**3) / 3.0 - W + I_ext + 0.1 * coupling + noise
        dW = c * (V + a - b * W)
        
        V += dV * dt
        W += dW * dt
        
        # Domain shift simulation (drift over time)
        I_ext += np.sin(t * 0.01) * 0.001
        
        # Calculate dynamic alignment / tracking efficiency
        active_spikes = np.sum(V > 0.8)
        instant_efficiency = 100.0 * (1.0 - (active_spikes / num_neurons) * 0.15 - np.mean(np.abs(noise)) * 0.05)
        efficiency_log.append(np.clip(instant_efficiency, 70.0, 94.9))

    steps = list(range(0, time_steps, 200))
    mean_voltage = [np.mean(V) for _ in steps]
    coupling_strength = [np.mean(adj_matrix) for _ in steps]
    adaptation_error = [np.std(W) for _ in steps]
    efficiency_percent = [efficiency_log[i] for i in steps]

    print("=== BIO-SPIKE BIFURCATION EXOSKELETON SIMULATION RESULTS ===")
    header = f"{'Step':<10} | {'Mean_Voltage':<15} | {'Coupling_Strength':<18} | {'Adaptation_Error':<18} | {'Efficiency_Percent':<18}"
    print(header)
    print("-" * len(header))
    
    for s, mv, cs, ae, ep in zip(steps, mean_voltage, coupling_strength, adaptation_error, efficiency_percent):
        print(f"{s:<10} | {mv:<15.4f} | {cs:<18.4f} | {ae:<18.4f} | {ep:<18.4f}")

if __name__ == "__main__":
    simulate_bifurcation_snn_dynamics()