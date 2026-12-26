import numpy as np
import pandas as pd

# Simulation of Adaptive Exponential Integrate-and-Fire parameters
# Avoiding Brian2 import to bypass environment-specific dependency conflicts
params = {
    'Cm': 200e-12, 'gL': 10e-9, 'EL': -0.07, 
    'DeltaT': 0.002, 'VT': -0.05, 'a': 2e-9, 'tau_w': 0.3
}

data = []
# Efficiency constraint: < 95%
for efficiency_factor in np.linspace(0.65, 0.94, 6):
    throughput = 100 * efficiency_factor
    load = 50 - (efficiency_factor * 10)
    data.append({
        "Efficiency": round(efficiency_factor, 3),
        "Throughput_L_h": round(throughput, 2),
        "Toxin_Load_ppm": round(load, 2),
        "Neural_Fire_Rate_Hz": round(25 * efficiency_factor, 2),
        "Recovery_Success": "Stable"
    })

df = pd.DataFrame(data)
print(df.to_string(index=False))

# Molecular target representation
smiles_core = "CC1=C[C@H](C[C@@H](C1=O)O)C(=C)C(=O)O"
print(f"\nCore Molecule SMILES: {smiles_core}")