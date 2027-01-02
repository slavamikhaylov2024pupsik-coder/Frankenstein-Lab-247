import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
from rdkit.Chem import Crippen
import scipy.integrate as integrate

def validate_chemistry():
    smiles_unit = "CC(C(=O)O)Oc1ccc(CC2NC(=O)NC2=O)cc1"
    mol = Chem.MolFromSmiles(smiles_unit)
    mw = Descriptors.MolWt(mol)
    logp = Crippen.MolLogP(mol)
    return mw, logp

def run_simulation():
    deg_rates = np.linspace(0.1, 0.6, 6)
    results = []
    
    print("--------------------------------------------------------------------------------")
    print(f"{'Deg_Rate':<10} | {'E_In(uJ)':<10} | {'E_Out(uJ)':<10} | {'Eff(%)':<8} | {'Integrals':<12} | {'State'}")
    print("--------------------------------------------------------------------------------")
    
    for k_deg in deg_rates:
        e_in = float(k_deg * 150.0)
        
        def decay_model(y, t, k):
            return -k * y
        
        t_span = np.linspace(0, 1.0, 50)
        sol = integrate.odeint(decay_model, e_in, t_span, args=(k_deg,))
        integrated_val = float(np.trapz(sol[:, 0], t_span))
        
        e_out = float(e_in * 0.4 + k_deg * 10.0)
        
        if e_out > e_in:
            e_out = e_in * 0.90
            
        efficiency = (e_out / e_in) * 100.0 if e_in > 0 else 0.0
        
        state_str = "Balanced-Flow" if efficiency < 90.0 else "Dynamic-Shift"
        
        results.append((k_deg, e_in, e_out, efficiency, integrated_val, state_str))
        print(f"{k_deg:<10.2f} | {e_in:<10.2f} | {e_out:<10.2f} | {efficiency:<8.1f} | {integrated_val:<12.1f} | {state_str}")

    print("--------------------------------------------------------------------------------")
    return results

if __name__ == "__main__":
    mw, logp = validate_chemistry()
    print(f"Substrate Monomer MW: {mw:.2f}, LogP: {logp:.2f}")
    res = run_simulation()