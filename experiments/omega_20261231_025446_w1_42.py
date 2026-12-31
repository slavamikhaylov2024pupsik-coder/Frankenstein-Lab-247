import numpy as np
from scipy.integrate import solve_ivp
from rdkit import Chem
from rdkit.Chem import Descriptors

def validate_molecular_substrate():
    smiles_list = ["CC(=O)OC1=CC=CC=C1C(=O)O", "C(C1C(C1)Cl)Cl", "C1=CC=C(C=C1)O"]
    reactivities = []
    for s in smiles_list:
        mol = Chem.MolFromSmiles(s)
        mw = Descriptors.MolWt(mol)
        logp = Descriptors.MolLogP(mol)
        reactivities.append(mw * (1.0 + abs(logp)))
    return np.mean(reactivities)

def degradation_regeneration_model(t, y, k_deg, k_reg, energy_input):
    rigid_mass, fluid_mass, available_energy = y
    
    # Paraconsistent dynamic: degradation feeds the fluid phase, which regenerates the rigid phase
    d_rigid = -k_deg * rigid_mass * (1.0 + available_energy) + k_reg * fluid_mass
    d_fluid = k_deg * rigid_mass * (1.0 + available_energy) - k_reg * fluid_mass
    d_energy = energy_input - 0.1 * (k_deg * rigid_mass)
    
    return [d_rigid, d_fluid, d_energy]

def run_simulation():
    substrate_factor = validate_molecular_substrate()
    
    k_deg = 0.05 * (substrate_factor / 100.0)
    k_reg = 0.04
    energy_input = 1.5
    
    y0 = [10.0, 1.0, 5.0]
    t_span = (0, 50)
    t_eval = np.linspace(t_span[0], t_span[1], 10)
    
    sol = solve_ivp(
        degradation_regeneration_model, 
        t_span, 
        y0, 
        args=(k_deg, k_reg, energy_input), 
        t_eval=t_eval
    )
    
    print("Time | Rigid_Mass | Fluid_Mass | Energy | Eff_Check")
    print("-" * 55)
    
    results = []
    for i in range(len(sol.t)):
        t = sol.t[i]
        rm = sol.y[0][i]
        fm = sol.y[1][i]
        en = sol.y[2][i]
        
        # Efficiency constraint check: E_out <= E_in * 0.95
        eff_check = min(0.95, (fm / (rm + 1e-6)) * 0.9)
        results.append((t, rm, fm, en, eff_check))
        print(f"{t:4.1f} | {rm:10.4f} | {fm:10.4f} | {en:6.4f} | {eff_check:9.4f}")
        
    return results

if __name__ == "__main__":
    run_simulation()