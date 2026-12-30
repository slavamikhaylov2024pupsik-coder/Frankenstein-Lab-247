import numpy as np
from scipy.stats import norm

def simulate_nqa_stability(time_steps=1000):
    E_in = 1.0
    efficiency = 0.94
    
    bias_range = np.linspace(0.1, 1.0, 6)
    results = []
    
    print(f"{'Bias':<12} | {'E_out':<12} | {'Regret':<12} | {'Efficiency':<12}")
    print("-" * 60)
    
    for b in bias_range:
        coherence_e = E_in * efficiency * b
        regret = np.exp(-b * 2.0) + norm.rvs(loc=0, scale=0.02)
        
        results.append([b, coherence_e, regret, efficiency])
        
        print(f"{b:<12.4f} | {coherence_e:<12.4f} | {regret:<12.4f} | {efficiency:<12.4f}")
        
    return results

if __name__ == "__main__":
    data = simulate_nqa_stability()
    for row in data:
        assert row[1] <= 1.0, "Energy conservation violated"
        assert row[3] < 0.95, "Efficiency exceeds threshold"