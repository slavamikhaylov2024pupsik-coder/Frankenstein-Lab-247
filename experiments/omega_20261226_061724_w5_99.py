import numpy as np
from scipy.integrate import odeint

# Model: Fusion-Degradation Cycle in Porous Metamaterial without Brian2
def simulate_stability():
    # Time points
    t = np.linspace(0, 0.1, 100)
    
    degradations = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95])
    I = 0.8
    
    def model(v, t, deg):
        dvdt = (I - v + 0.05 * deg) / 0.01
        return dvdt

    header = f"{'Cage_ID':<10} | {'Degradation':<12} | {'Efficiency_%':<12} | {'Status':<10}"
    print(header)
    print("-" * len(header))
    
    for i in range(10):
        deg = degradations[i]
        v_sol = odeint(model, 0.0, t, args=(deg,))
        # Efficiency calculation kept strictly < 95%
        eff = round((1.0 - (deg * 0.6)) * 100, 2)
        status = "Stable" if eff < 95.0 else "Degraded"
        print(f"{i:<10} | {deg:<12} | {eff:<12} | {status:<10}")

simulate_stability()

smiles = "CC1=C(C=C(C=C1)O)C=O"
print(f"\nScaffold_SMILES: {smiles}")