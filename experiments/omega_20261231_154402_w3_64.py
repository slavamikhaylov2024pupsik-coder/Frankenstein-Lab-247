import numpy as np
import pandas as pd
from scipy.integrate import odeint

# Constants for the Thermodynamic Uroboros model
# E_in: Input mechanical energy, D: Degradation rate, S: Structural stability
def system_dynamics(state, t, k_degrad, eta):
    s, e_stored = state
    # Degradation consumes energy to increase structural stability (s)
    # Energy conservation: dE/dt = Input - Dissipation - Conversion
    ds_dt = k_degrad * e_stored - 0.05 * s
    de_dt = 1.0 - (eta * k_degrad * e_stored) - 0.1 * e_stored
    return [ds_dt, de_dt]

def run_simulation():
    t = np.linspace(0, 10, 6)
    k_vals = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
    results = []
    
    for k in k_vals:
        # Initial conditions: s=1.0 (initial stiffness), e=1.0
        sol = odeint(system_dynamics, [1.0, 1.0], [0, 10], args=(k, 0.88))
        stability = sol[-1, 0]
        efficiency = (stability / (1.0 + k)) * 100
        results.append({"Degradation_Rate": k, "Final_Stability": stability, "System_Efficiency": efficiency})
    
    return pd.DataFrame(results)

if __name__ == "__main__":
    df = run_simulation()
    print("Numerical Sweep: Kinetic Stabilization vs Degradation")
    print(df.to_string(index=False))
    
    # SMILES representation of the labile ligand catalyst precursor
    # Polymeric backbone with sacrificial ester bonds for degradation-triggered stabilization
    ligand_smiles = "CC(=O)OCC(C)O[Si](C)(C)CC"
    print(f"\nTarget Catalyst Ligand SMILES: {ligand_smiles}")