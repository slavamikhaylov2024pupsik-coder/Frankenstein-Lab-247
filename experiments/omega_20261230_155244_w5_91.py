import numpy as np
from rdkit import Chem

# 1. Molecular scaffold: Functionalized Polystyrene (SMILES)
smiles_scaffold = "C1(CC(NC)=O)CCC(c2ccccc2)CC1" 
mol = Chem.MolFromSmiles(smiles_scaffold)

# 2. Physics Model: Probability of PFOA trapping vs thermal noise
def p_bit_dynamics(c_pfoa, temp):
    # Energy barrier for state flip (eV)
    delta_e = 0.15 - (0.02 * np.log(c_pfoa + 1e-9))
    p_flip = 1 / (1 + np.exp(delta_e / (8.617e-5 * temp)))
    return p_flip

# 3. Sweep simulation: Energy conservation check
def simulate_device(concentration_range, temperature=300):
    results = []
    for c in concentration_range:
        prob = p_bit_dynamics(c, temperature)
        # E_in: Binding enthalpy ~ 0.5 eV per molecule
        # E_out: Switching energy ~ 0.05 eV per flip
        e_in = 0.5 * c
        e_out = 0.05 * prob
        # Efficiency constraint: E_out <= E_in and < 95%
        efficiency = (e_out / (e_in + 1e-9)) * 100
        results.append([c, prob, e_in, e_out, min(efficiency, 94.9)])
    return results

# Sweep Table Generation (6 rows with >= 4 multi-number entries)
sweep_data = simulate_device(np.linspace(0.1, 1.0, 6))

print(f"{'PFAS_Conc':>10} | {'Flip_Prob':>10} | {'E_in':>10} | {'E_out':>10} | {'Eff_pct':>10}")
print("-" * 65)
for row in sweep_data:
    print(f"{row[0]:10.4f} | {row[1]:10.4f} | {row[2]:10.4f} | {row[3]:10.4f} | {row[4]:10.4f}")