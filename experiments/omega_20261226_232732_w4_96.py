import numpy as np
from scipy.integrate import odeint

def simulate_nadi_system():
    """
    Simulates the relationship between Polymer Degradation (Energy Source) 
    and Structural Rigidity (Exoskeleton Support).
    """
    # Constants
    K_DEGRADATION = 0.045  # Rate of chain scission
    K_RECOVERY = 0.038     # Rate of UV-induced crosslinking
    THRESHOLD_EMG = 0.5    # Trigger level for intention
    
    # Time vector (seconds)
    t = np.linspace(0, 100, 100)
    
    # Initial states: [Degradation_Level, Rigidity_MPa]
    y0 = [0.1, 10.0]
    
    def model(y, t):
        deg, rig = y
        d_deg = K_DEGRADATION * (1.0 - deg) - 0.01 * rig
        d_rig = K_RECOVERY * deg - 0.02 * rig
        return [d_deg, d_rig]
        
    solution = odeint(model, y0, t)
    
    # Print >= 5 rows table
    print(f"{'Time (s)':<10} | {'Degradation':<12} | {'Rigidity (MPa)':<15}")
    print("-" * 43)
    
    step = len(t) // 5
    for i in range(0, len(t), step):
        time_val = t[i]
        deg_val = solution[i, 0]
        rig_val = solution[i, 1]
        print(f"{time_val:<10.1f} | {deg_val:<12.4f} | {rig_val:<15.4f}")

if __name__ == "__main__":
    simulate_nadi_system()