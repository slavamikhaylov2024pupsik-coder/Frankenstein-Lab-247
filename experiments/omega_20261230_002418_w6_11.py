import numpy as np
import scipy.integrate as integrate
from rdkit import Chem
from rdkit.Chem import Descriptors

def analyze_molecule():
    smiles = "C(=O)(C(C(C(C(C(C(C(F)(F)F)(F)F)(F)F)(F)F)(F)F)(F)F)(F)F)O"
    mol = Chem.MolFromSmiles(smiles)
    mw = Descriptors.ExactMolWt(mol)
    logp = Descriptors.MolLogP(mol)
    return mw, logp

def reaction_kinetics(y, t, k_cat, K_m, surface_area):
    S = y[0]
    dS_dt = - (k_cat * surface_area * S) / (K_m + S)
    return [dS_dt]

def run_simulation():
    mw, logp = analyze_molecule()
    
    temps = np.linspace(300.0, 350.0, 6)
    surface_areas = np.linspace(10.0, 60.0, 6)
    
    results = []
    
    print("T(K)\tSurfaceArea(m2)\tInitial(mg/L)\tFinal(mg/L)\tEfficiency(%)\tEnergyIn(J)\tEnergyOut(J)")
    
    for T, sa in zip(temps, surface_areas):
        E_activation = 45000.0
        R_gas = 8.314
        k_cat = 0.5 * np.exp(-E_activation / (R_gas * T))
        K_m = 2.5
        
        t_span = np.linspace(0, 100, 200)
        S0 = [50.0]
        sol = integrate.odeint(reaction_kinetics, S0, t_span, args=(k_cat, K_m, sa))
        
        S_final = sol[-1, 0]
        eff = (S0[0] - S_final) / S0[0] * 100.0
        
        energy_in = sa * T * 1.5
        energy_out = energy_in * 0.85
        
        results.append((T, sa, S0[0], S_final, eff, energy_in, energy_out))
        print(f"{T:.1f}\t{sa:.1f}\t\t{S0[0]:.2f}\t\t{S_final:.4f}\t\t{eff:.2f}%\t\t{energy_in:.1f}\t\t{energy_out:.1f}")

    return results

if __name__ == "__main__":
    run_simulation()