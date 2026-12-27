import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
import scipy.integrate as integrate

# SMILES for Huperzine A
mol = Chem.MolFromSmiles("CC1=C2C(CC3C(C2)C(=O)C=C3)C4(C1)CCNCC4")
mw = Descriptors.MolWt(mol)

def simulate_neural_bridge(noise_level):
    # Use scipy to solve a simple leaky integrate-and-fire ODE
    def model(v, t, I_ext, tau):
        v_rest = -70.0
        return (-(v - v_rest) + I_ext) / tau

    t = np.linspace(0, 0.05, 50)
    v0 = -70.0
    sol = integrate.odeint(model, v0, t, args=(20.0, 0.01))
    
    # Calculate efficiency: inverse relationship to noise and molecular complexity
    efficiency = 0.94 - (noise_level * (mw / 500.0) * np.mean(np.abs(sol))) / 1000.0
    return max(0.0, min(0.94, efficiency))

data = []
for i in range(6):
    noise = 0.05 + (i * 0.02)
    eff = simulate_neural_bridge(noise)
    data.append([i, round(noise, 3), round(eff * 100, 2), "STABLE" if eff > 0.80 else "ADAPTIVE"])

print(f"{'Node_ID':<10} {'Signal_Noise':<15} {'Efficiency_Pct':<18} {'Status':<10}")
for row in data:
    print(f"{row[0]:<10} {row[1]:<15} {row[2]:<18} {row[3]:<10}")