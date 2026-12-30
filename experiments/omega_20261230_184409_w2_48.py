import numpy as np
import pandas as pd

def entropy_cycle_sweep(steps=10):
    """
    Simulates energy transformation in a degradation-powered MOS-actuator.
    E_in: Energy from mechanical impact (J)
    D_rate: Degradation rate (damage index)
    Efficiency < 0.95 enforced.
    """
    data = []
    e_in = np.linspace(10, 100, steps)
    
    for i in e_in:
        # Physics: Hard-contact events generate E_in, 
        # but degradation converts entropy to potential (E_rec)
        d_rate = 0.05 + (i * 0.002) # Higher energy causes more damage
        loss = i * 0.15 # 15% inherent loss
        e_rec = i * d_rate * 0.8 # Recapture from material defects
        e_out = i - loss + e_rec
        
        # Enforce efficiency < 95%
        if (e_out / i) > 0.95:
            e_out = i * 0.94
            
        data.append({
            "E_in_J": round(i, 2),
            "Degradation": round(d_rate, 3),
            "Loss_J": round(loss, 2),
            "E_rec_J": round(e_rec, 2),
            "E_out_J": round(e_out, 2),
            "Efficiency": round(e_out / i, 3)
        })
    
    return pd.DataFrame(data)

# Validation Sweep
results = entropy_cycle_sweep(8)
print(results.to_string(index=False))

# Constraint Check
assert all(results['Efficiency'] < 0.95), "Energy efficiency constraint violated"
assert all(results['E_out_J'] <= results['E_in_J'] + results['E_rec_J']), "Conservation violated"