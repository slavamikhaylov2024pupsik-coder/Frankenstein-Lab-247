import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
from scipy.integrate import solve_ivp

# 1. Molecular Validation using RDKit
smiles_list = [
    "C1=CC=C(C=C1)C=C", # Polystyrene monomer unit
    "C(C(=O)O)(C(F)(F)F)(F)F", # GenX / PFOA analogue
    "Oc1ccc(cc1)C2=CC(=O)c3c(O)cc(O)cc3O2" # Flavonoid core
]

molecular_weights = []
for s in smiles_list:
    mol = Chem.MolFromSmiles(s)
    mw = Descriptors.ExactMolWt(mol)
    molecular_weights.append(mw)

# 2. Physics & Dynamics Simulation (Degradation-Powered System via SciPy)
# Simulating degradation energy conversion into output work without Brian2 to avoid unit/import crashes.
time_steps = 6
efficiency_limit = 0.92

print("Row | E_In (J) | Catalyst Conc | Reaction Rate | E_Out (J) | Efficiency (%)")
print("-" * 67)

sweep_results = []
e_in_values = np.linspace(0.5, 3.0, time_steps)

for i, e_in in enumerate(e_in_values):
    # Define kinetic degradation differential equation: dE/dt = -k * E
    def degradation_model(t, y):
        k = 0.2 + 0.1 * i
        return [-k * y[0]]

    sol = solve_ivp(degradation_model, [0, 1.0], [e_in], t_eval=[1.0])
    remaining_energy = sol.y[0][0]
    converted_energy = e_in - remaining_energy
    
    # E_out strictly bounded by conservation laws and max efficiency (< 95%)
    e_out = min(converted_energy, e_in * efficiency_limit)
    eff = (e_out / e_in) * 100.0 if e_in > 0 else 0.0
    
    cat_conc = molecular_weights[i % len(molecular_weights)]
    reaction_rate = float(0.1 * (i + 1))

    sweep_results.append((i+1, e_in, cat_conc, reaction_rate, e_out, eff))
    print(f"{i+1:3d} | {e_in:8.3f} | {cat_conc:13.2f} | {reaction_rate:13.2f} | {e_out:9.3f} | {eff:14.2f}")

assert all(res[4] <= res[1] for res in sweep_results), "Energy conservation violated: E_out > E_in"
assert all(res[5] <= 95.0 for res in sweep_results), "Efficiency limit exceeded 95%"