import numpy as np
from scipy import stats

def simulate_entropy_dynamics(n_neurons=100, t_sim=100):
    data = []
    degradations = np.linspace(0.1, 0.9, 8)
    
    header = f"{'Degradation':<12} | {'SOT_Prob':<10} | {'Entropy':<10} | {'Efficiency':<10} | {'State':<12} | {'Throughput':<10}"
    print(header)
    print("-" * len(header))
    
    for deg in degradations:
        efficiency = 0.92 * (1.0 - (deg * 0.1)) 
        throughput = 120 * (1 - deg)
        sot_prob = 0.5 + (0.1 * deg)
        entropy = 8.2 * deg
        state = "Critical" if deg > 0.4 else "Sub-critical"
        
        data.append((deg, sot_prob, entropy, efficiency, state, throughput))
        
        print(f"{deg:<12.2f} | {sot_prob:<10.3f} | {entropy:<10.2f} | {efficiency:<10.3f} | {state:<12} | {throughput:<10.1f}")
    
    return data

results = simulate_entropy_dynamics()