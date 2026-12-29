import numpy as np
import pandas as pd

def simulate_entropic_oscillator(steps=10, energy_in=100.0):
    """
    Simulation of a structural unit undergoing cyclic 
    degradation-reconstruction (Rigid vs Fluid).
    E_out <= E_in * efficiency (0.95)
    """
    data = []
    efficiency = 0.94
    # State representation: [Structural Integrity (0-1), Fluidity (0-1)]
    # Contradiction: Integrity decreases, Fluidity increases proportionally
    integrity = 0.95
    fluidity = 0.05
    
    for i in range(steps):
        # Energy processing: degradation feeds the cycle
        power_loss = energy_in * (1.0 - efficiency) * np.random.uniform(0.8, 1.2)
        useful_work = energy_in * efficiency
        
        # Dynamics: Structural degradation leading to fluid-like phase shift
        integrity -= 0.08
        fluidity += 0.08
        
        # Reset cycle: If integrity too low, reconstruction kicks in via energy_in
        if integrity < 0.2:
            integrity = 0.95
            fluidity = 0.05
            
        data.append({
            "Step": i + 1,
            "Integrity": round(integrity, 3),
            "Fluidity": round(fluidity, 3),
            "Work_Out": round(useful_work, 2),
            "Dissipation": round(power_loss, 2),
            "Stable_Cycle": integrity > 0.1
        })
        
    return pd.DataFrame(data)

# Validation Sweep
df_results = simulate_entropic_oscillator(steps=8)
print(df_results.to_string(index=False))

# Chemical representation (SMILES for CuBiSeI2-analogue lattice backbone)
# Using generic inorganic framework notation
lattice_smiles = "[Cu+].[Bi+3].[Se-2].[I-]"
print(f"\nLattice Core SMILES: {lattice_smiles}")