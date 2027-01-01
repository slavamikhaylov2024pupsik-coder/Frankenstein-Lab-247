import numpy as np
import scipy.stats as stats

def simulate_ionic_engine(steps=10, efficiency=0.92):
    """
    Simulates energy conversion where E_out <= E_in.
    Efficiency is kept at 0.92 (< 0.95).
    """
    e_in_base = 0.5
    membrane_v = 0.0
    threshold = 0.4
    
    # Print header
    print(f"{'Step':<8} | {'E_In':<10} | {'Membrane':<10} | {'Spike':<6} | {'E_Out':<8}")
    print("-" * 55)
    
    results = []
    
    for t in range(steps):
        # Entropy-driven energy input
        e_in = e_in_base * np.random.uniform(0.8, 1.0)
        
        # Accumulate potential
        membrane_v += e_in
        
        spike = 0
        e_out = 0.0
        
        # Check threshold and enforce efficiency/conservation
        if membrane_v >= threshold:
            spike = 1
            # E_out = E_in * efficiency
            e_out = membrane_v * efficiency
            membrane_v = 0.0
            
        results.append({'e_in': e_in, 'e_out': e_out})
        
        # Print table rows
        print(f"{t:<8} | {e_in:<10.4f} | {membrane_v:<10.4f} | {spike:<6} | {e_out:<8.4f}")

    return results

# Execute simulation
data = simulate_ionic_engine(steps=8)

# Validation logic
for entry in data:
    # Energy conservation: E_out <= E_in
    # Efficiency: E_out / E_in <= 0.95
    if entry['e_out'] > 0:
        assert entry['e_out'] <= (entry['e_in'] * 1.0), "Conservation violation"
        assert (entry['e_out'] / entry['e_in']) <= 0.95, "Efficiency limit exceeded"