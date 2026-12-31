import numpy as np
import networkx as nx
from scipy.integrate import odeint

def simulate_rdni_cycle(steps=100, degradation_rate=0.015, noise_sigma=0.5):
    """
    Simulates the paraconsistent thermodynamic-neural cycle of the RDNI device.
    A: Rigid state parameter (Elastic modulus G in MPa)
    Non-A: Fluid state parameter (Viscosity eta in Pa*s)
    Coupled via degradation energy E_deg fueling the recurrent neural network.
    """
    time = np.linspace(0, 10, steps)
    
    # Initial state vectors
    rigid_matrix = np.zeros(steps)
    fluid_matrix = np.zeros(steps)
    energy_pool = np.zeros(steps)
    neural_activity = np.zeros(steps)
    
    # Initial conditions
    rigid_matrix[0] = 100.0  # High rigidity (MPa)
    fluid_matrix[0] = 0.01   # Low viscosity
    energy_pool[0] = 50.0    # Initial chemical energy (J)
    neural_activity[0] = 0.1
    
    results = []
    
    for i in range(1, steps):
        # Degradation of rigid phase into fluid/energy (A -> non-A pathway)
        degradation = degradation_rate * rigid_matrix[i-1] * (1.0 + noise_sigma * np.random.randn())
        
        # Energy balance (E_out <= E_in, efficiency capped at 85%)
        e_in = degradation * 1.2
        e_consumed = min(e_in * 0.85, energy_pool[i-1] + e_in)
        
        energy_pool[i] = max(0.0, energy_pool[i-1] + e_in - e_consumed)
        
        # Neural network state update (approximating recurrent dynamics x_dot = -x + JS(x))
        j_coupling = 1.2
        s_func = np.tanh(neural_activity[i-1])
        d_neural = -neural_activity[i-1] + j_coupling * s_func + 0.1 * energy_pool[i]
        neural_activity[i] = np.clip(neural_activity[i-1] + 0.1 * d_neural, 0.0, 10.0)
        
        # Control feedback: Neural activity triggers electro-rheological re-rigidification
        restoration = neural_activity[i] * 5.0
        
        rigid_matrix[i] = max(1.0, min(200.0, rigid_matrix[i-1] - degradation + restoration))
        fluid_matrix[i] = max(0.001, 100.0 / rigid_matrix[i])
        
        total_system_energy = energy_pool[i] + rigid_matrix[i] * 0.1
        efficiency = min(0.95, (restoration / max(degradation, 1e-5)) * 0.8)
        
        results.append({
            "step": i,
            "time": time[i],
            "rigidity_MPa": rigid_matrix[i],
            "viscosity_Pa_s": fluid_matrix[i],
            "energy_pool_J": energy_pool[i],
            "neural_act": neural_activity[i],
            "efficiency": efficiency
        })
        
    return results

if __name__ == "__main__":
    sim_data = simulate_rdni_cycle(steps=10)
    
    print("Step | Time(s) | Rigidity(MPa) | Viscosity(Pa*s) | Energy(J) | NeuralAct | Efficiency")
    print("-" * 75)
    for row in sim_data:
        print(f"{row['step']:4d} | {row['time']:7.2f} | {row['rigidity_MPa']:13.3f} | {row['viscosity_Pa_s']:15.4f} | {row['energy_pool_J']:9.3f} | {row['neural_act']:9.3f} | {row['efficiency']:10.3f}")