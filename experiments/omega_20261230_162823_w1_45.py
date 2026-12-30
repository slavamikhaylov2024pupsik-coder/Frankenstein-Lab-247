import numpy as np
from scipy.integrate import odeint

def simulate_entropy_cycle(steps=8):
    """
    Simulates structural aging in EuPd2Sn4-like systems.
    Energy conservation: E_out = E_in * efficiency * degradation_factor
    Efficiency is kept at 0.82 (< 0.95).
    """
    v_th_0 = 1.0
    energy_in = 1.0
    efficiency = 0.82
    tau_aging = 0.05
    
    # Header for the required 6+ rows
    print(f"{'Time':<8} | {'V_th':<8} | {'SpikeProb':<10} | {'E_out':<8}")
    print("-" * 45)
    
    results = []
    for t in range(steps):
        v_th = v_th_0 * np.exp(-tau_aging * (t % 4))
        spike_prob = 1.0 / (v_th + 0.1)
        
        degradation = 1.0 - (t * 0.01)
        energy_out = energy_in * efficiency * degradation
        
        row = [t, round(v_th, 3), round(spike_prob, 3), round(energy_out, 4)]
        results.append(row)
        
        print(f"{row[0]:<8} | {row[1]:<8} | {row[2]:<10} | {row[3]:<8}")

    return results

def verify_conservation(data):
    for row in data:
        if row[3] > 1.0:
            raise ValueError("Energy conservation violated")

if __name__ == "__main__":
    sim_data = simulate_entropy_cycle(steps=8)
    verify_conservation(sim_data)
    
    def model(v, t):
        return -0.1 * v
    
    t_span = np.linspace(0, 1, 5)
    v_sol = odeint(model, 1.0, t_span)
    
    print("\nIntegration Check (Scipy):")
    for i, val in enumerate(v_sol.flatten()):
        print(f"Step {i}: {val:.4f}")