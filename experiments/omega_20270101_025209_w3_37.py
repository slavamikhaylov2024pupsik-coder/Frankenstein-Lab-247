import numpy as np
from scipy.integrate import solve_ivp
from rdkit import Chem
from rdkit.Chem import Descriptors

def validate_molecular_substrate():
    smiles = "C=CC1=CC=C(C=C1)C(=O)O"  # Model functionalized monomer unit for reactive plastic interface
    mol = Chem.MolFromSmiles(smiles)
    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
    return mw, logp

def reactor_dynamics(t, y, k_sorption, k_degrad, eta_eff):
    C_pollutant, C_metal, E_stored = y
    
    # Mass action kinetics for pollutant and heavy metal sorption/degradation
    # Energy input via chemical/photo-gradient bound by conservation laws
    dC_pollutant_dt = -k_sorption * C_pollutant * (1.0 - E_stored / 100.0)
    dC_metal_dt = -k_degrad * C_metal * eta_eff
    dE_stored_dt = 0.05 * C_pollutant * eta_eff - 0.01 * E_stored
    
    return [dC_pollutant_dt, dC_metal_dt, dE_stored_dt]

def run_simulation():
    mw, logp = validate_molecular_substrate()
    print(f"Validated Interfacial Monomer MW: {mw:.2f}, LogP: {logp:.2f}")
    
    # Initial conditions: [Pollutant concentration, Heavy metal concentration, Stored energy buffer]
    y0 = [100.0, 50.0, 10.0]
    t_span = (0.0, 50.0)
    t_eval = np.linspace(t_span[0], t_span[1], 7)
    
    k_sorption = 0.08
    k_degrad = 0.05
    eta_eff = 0.85  # Strictly < 0.95 obeying physics constraints
    
    sol = solve_ivp(reactor_dynamics, t_span, y0, args=(k_sorption, k_degrad, eta_eff), t_eval=t_eval)
    
    print("\n--- BIER Numerical Sweep Table ---")
    print(f"{'Time':<8} | {'Pollutant':<12} | {'Heavy Metal':<12} | {'Energy Buffer':<14} | {'Efficiency':<10}")
    print("-" * 65)
    
    for i in range(len(sol.t)):
        t_val = sol.t[i]
        p_val = sol.y[0][i]
        m_val = sol.y[1][i]
        e_val = sol.y[2][i]
        eff_val = eta_eff * 100.0
        print(f"{t_val:<8.1f} | {p_val:<12.3f} | {m_val:<12.3f} | {e_val:<14.3f} | {eff_val:<10.1f}%")

if __name__ == "__main__":
    run_simulation()