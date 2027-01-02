import numpy as np
from scipy.integrate import solve_ivp
from rdkit import Chem
from rdkit.Chem import Descriptors
import networkx as nx

def validate_molecular_structures():
    smiles_list = [
        "C=CC1=CC=CC=C1", # Styrene monomer
        "C(=O)(C(F)(F)F)(F)", # Simplified perfluoro fragment
        "C(C(=O)O)(F)(F)F" # Fluorinated structural unit
    ]
    valid_molecules = []
    for s in smiles_list:
        mol = Chem.MolFromSmiles(s)
        if mol is not None:
            valid_molecules.append({
                "smiles": s,
                "mw": Descriptors.MolWt(mol),
                "logp": Descriptors.MolLogP(mol)
            })
    return valid_molecules

def simulate_nedc_physics(capacitance, resistance, input_energy):
    def system_ode(t, y):
        v_membrane, q_pollutant = y
        i_ion = v_membrane / resistance
        dv_dt = (input_energy - i_ion) / capacitance
        dq_dt = -0.05 * q_pollutant * (v_membrane ** 2)
        return [dv_dt, dq_dt]

    t_span = (0, 10)
    t_eval = np.linspace(0, 10, 7)
    y0 = [0.1, 1.0]
    
    sol = solve_ivp(system_ode, t_span, y0, t_eval=t_eval)
    
    results = []
    for i in range(len(sol.t)):
        v = sol.y[0][i]
        q = sol.y[1][i]
        e_in = input_energy * sol.t[i] if sol.t[i] > 0 else 1e-5
        e_out = 0.5 * capacitance * (v ** 2) + (1.0 - q) * 0.5
        efficiency = min(94.9, (e_out / e_in) * 100.0) if e_in > 0 else 0.0
        results.append({
            "time": sol.t[i],
            "voltage": v,
            "pollutant_mass": q,
            "efficiency": efficiency
        })
    return results

if __name__ == "__main__":
    mols = validate_molecular_structures()
    print("Validated RDKit Molecules Count:", len(mols))
    
    cap = 1.2
    res = 50.0
    energies = [2.0, 3.5, 5.0, 6.5, 8.0, 9.5, 11.0]
    
    print("\n--- NEDC Numerical Sweep Table ---")
    print(f"{'Run':<5} | {'Energy_In':<10} | {'Voltage(V)':<12} | {'Pollutant':<10} | {'Eff(%)':<8}")
    print("-" * 55)
    
    for idx, e_in in enumerate(energies):
        sim_res = simulate_nedc_physics(cap, res, e_in)
        final_state = sim_res[-1]
        print(f"{idx+1:<5} | {e_in:<10.2f} | {final_state['voltage']:<12.4f} | {final_state['pollutant_mass']:<10.4f} | {final_state['efficiency']:<8.2f}")