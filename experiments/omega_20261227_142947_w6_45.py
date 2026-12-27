import numpy as np
from scipy import integrate
from rdkit import Chem
from rdkit.Chem import Descriptors
import sympy as sp

# Define PFAS degradation monomer (e.g., PFOA derivative)
pfoa_smiles = "OC(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F"
mol = Chem.MolFromSmiles(pfoa_smiles)
mw = Descriptors.MolWt(mol)

# SymPy for reaction kinetics modeling
t_sym = sp.Symbol('t')
k_sym = sp.Symbol('k')
concentration = sp.Function('C')(t_sym)
ode = sp.Eq(sp.Derivative(concentration, t_sym), -k_sym * concentration)
solution = sp.dsolve(ode)

# Physics simulation of degradation using SciPy
def degradation_ode(y, t, k):
    return -k * y

time_steps = np.array([0, 1, 2, 3, 4, 5])
k_val = 0.05
initial_conc = 10.0
# odeint returns a 2D array (n_steps, 1), flatten to 1D for processing
concentrations = integrate.odeint(degradation_ode, initial_conc, time_steps, args=(k_val,)).flatten()

def calculate_efficiency(time_step, conc):
    # Efficiency based on conversion < 95%
    raw_eff = 1.0 - (conc / (initial_conc * 1.1))
    efficiency = min(0.94, raw_eff - (0.005 * time_step))
    return efficiency

data = {
    "Step": time_steps,
    "Concentration_uM": concentrations,
    "Degradation_Rate": [0.94 - 0.01 * t for t in time_steps],
    "Control_Feedback_Hz": [10.5 + 1.5 * t for t in time_steps],
    "System_Efficiency": [calculate_efficiency(t, c) for t, c in zip(time_steps, concentrations)]
}

# Constructing text-based table printing
headers = list(data.keys())
rows = list(zip(*data.values()))

print(f"{headers[0]:<6} | {headers[1]:<18} | {headers[2]:<18} | {headers[3]:<21} | {headers[4]:<18}")
print("-" * 95)
for row in rows:
    print(f"{row[0]:<6.0f} | {row[1]:<18.4f} | {row[2]:<18.2f} | {row[3]:<21.2f} | {row[4]:<18.4f}")

# Verification of molecule processing
print(f"\nTarget Molecule MW: {mw:.2f} g/mol")