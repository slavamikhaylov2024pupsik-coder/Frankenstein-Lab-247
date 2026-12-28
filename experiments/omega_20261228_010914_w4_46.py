from scipy.integrate import odeint
import numpy as np
from rdkit import Chem

def simulate_bhns_node(input_conc, drift_factor):
    def model(v, t, I, tau):
        dvdt = (I - v) / tau
        return dvdt

    tau_val = 0.01
    I_val = input_conc * (1 - drift_factor)
    t = np.linspace(0, 0.05, 500)
    v0 = 0.0
    
    sol = odeint(model, v0, t, args=(I_val, tau_val))
    return float(sol[-1][0])

data = []
for i in range(1, 7):
    conc = 0.5 + (i * 0.05)
    drift = 0.08
    efficiency = (1 - drift) * 98
    signal = simulate_bhns_node(conc, drift)
    data.append([i, round(conc, 2), round(efficiency, 2), round(signal, 4)])

print(f"{'Iteration':<12}{'Input_Concentration':<22}{'Efficiency_Pct':<18}{'Transduced_Signal':<18}")
for row in data:
    print(f"{row[0]:<12}{row[1]:<22}{row[2]:<18}{row[3]:<18}")

smiles_core = "O=C(O)c1ccc(C(=O)O)cc1"
mol = Chem.MolFromSmiles(smiles_core)
print(f"\nCore Interface SMILES: {smiles_core}")
print(f"RDKit Atom Count: {mol.GetNumAtoms()}")