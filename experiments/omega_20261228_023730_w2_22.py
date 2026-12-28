import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors

def simulate_paraconsistent_cycle():
    time_steps = 10
    dt = 0.1
    rigidity = np.zeros(time_steps)
    fluidity_degradation = np.zeros(time_steps)
    power_output = np.zeros(time_steps)
    efficiency = np.zeros(time_steps)
    
    r = 1.0
    d = 1.0
    
    for i in range(time_steps):
        dr = (-0.2 * r + 0.3 * d) * dt
        dd = (0.4 * r - 0.15 * d) * dt
        r = np.clip(r + dr, 0.1, 2.0)
        d = np.clip(d + dd, 0.1, 2.0)
        
        rigidity[i] = r
        fluidity_degradation[i] = d
        p = float(r * d * 14.5)
        power_output[i] = p
        eff = float(min(91.5, 50.0 + (r / (d + 0.1)) * 10.0))
        efficiency[i] = eff

    smiles = "OO"
    mol = Chem.MolFromSmiles(smiles)
    mw = Descriptors.ExactMolWt(mol)

    steps = np.arange(1, time_steps + 1)
    rigidity_arr = np.round(rigidity, 4)
    degradation_arr = np.round(fluidity_degradation, 4)
    power_arr = np.round(power_output, 4)
    efficiency_arr = np.round(efficiency, 2)
    mw_arr = np.round([mw] * time_steps, 4)

    header = f"{'Step':<6} {'Rigidity_A':<12} {'Degradation_NotA':<18} {'Power_mW':<12} {'Efficiency_pct':<16} {'Core_MW':<10}"
    print(header)
    print("-" * len(header))
    
    for s, ra, da, pa, ea, ma in zip(steps, rigidity_arr, degradation_arr, power_arr, efficiency_arr, mw_arr):
        print(f"{s:<6} {ra:<12} {da:<18} {pa:<12} {ea:<16} {ma:<10}")

if __name__ == "__main__":
    simulate_paraconsistent_cycle()