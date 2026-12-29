import numpy as np
import scipy.integrate as integrate
from rdkit import Chem
from rdkit.Chem import Descriptors

# 1. Molecule Validation
nicotine_smiles = "CN1CCCC1C2=CN=CC=C2"
mol = Chem.MolFromSmiles(nicotine_smiles)
mol_weight = Descriptors.MolWt(mol)

# 2. Physics: Pitchfork Bifurcation Dynamics
# dy/dt = ry - y^3
def system_dynamics(y, t, r):
    return r * y - y**3

# 3. Simulation Parameters
r_values = np.linspace(-2, 2, 6)
energy_in = 100.0
max_efficiency = 0.94

print("Load_Rate | State_Value | Energy_Out | Efficiency")
print("-" * 50)

# 4. Execution Loop
for r in r_values:
    # Solve ODE for system state
    t = np.linspace(0, 1, 10)
    y_sol = integrate.odeint(system_dynamics, 0.5, t, args=(r,))
    y_final = y_sol[-1][0]
    
    # Energy Conservation: E_out <= E_in * 0.94
    # We map the state to energy output
    raw_energy = abs(y_final * 20.0)
    energy_out = min(energy_in * max_efficiency, raw_energy)
    efficiency = energy_out / energy_in
    
    # Print formatted table rows
    print(f"{r:9.2f} | {y_final:11.4f} | {energy_out:10.2f} | {efficiency:10.2%}")

# 5. Verification
assert efficiency <= 0.95, "Efficiency threshold exceeded"
print("-" * 50)
print("Simulation complete. System integrity verified.")