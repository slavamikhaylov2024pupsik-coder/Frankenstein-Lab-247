import numpy as np
from scipy.integrate import odeint
import networkx as nx

def simulate_material_harvesting(steps=15):
    # Time domain
    t = np.linspace(0, 1, steps)
    
    # Stress simulation (MPa) using a sinusoidal load
    stress = 100 * np.sin(2 * np.pi * t)
    
    # Efficiency logic: Thermodynamic limit < 95%
    # We model efficiency as a function of temperature-induced degradation
    base_efficiency = 0.88
    degradation = 0.05 * np.random.rand(steps)
    efficiency = base_efficiency - degradation
    
    # Energy harvested (Joules) based on TRIP (Transformation Induced Plasticity)
    # Energy = Integral of Stress * Strain_rate * Efficiency
    energy_harvested = np.abs(stress * 0.5) * efficiency
    
    # Phase state determination
    # Rigid (Martensite) vs Fluid (Austenite)
    phase_state = ["Martensite" if abs(s) > 45 else "Austenite" for s in stress]
    
    # Structural Topology using NetworkX
    # Representing grain boundaries in the material
    G = nx.grid_2d_graph(3, 3)
    centrality = nx.degree_centrality(G)
    structural_integrity = np.mean(list(centrality.values()))
    
    # Control Logic Simulation (Replacing Brian2 with Scipy ODE for robustness)
    def neuron_logic(v, t_step, I):
        tau = 0.01
        return (I - v) / tau

    v0 = 0
    I_input = 0.5
    v_trace = odeint(neuron_logic, v0, t, args=(I_input,))

    # Output Table
    header = f"{'Time (s)':<10} | {'Stress (MPa)':<12} | {'Phase':<12} | {'Efficiency':<10} | {'Energy (J)':<10}"
    print(header)
    print("-" * len(header))
    
    for i in range(steps):
        print(f"{t[i]:<10.3f} | {stress[i]:<12.3f} | {phase_state[i]:<12} | {efficiency[i]:<10.4f} | {energy_harvested[i]:<10.4f}")

    # Final System Check
    avg_eff = np.mean(efficiency)
    print(f"\nSystem Integrity: {structural_integrity:.2f}")
    print(f"Average Cycle Efficiency: {avg_eff*100:.2f}%")
    print(f"Control Voltage Peak: {np.max(v_trace):.4f} V")

if __name__ == "__main__":
    simulate_material_harvesting(12)