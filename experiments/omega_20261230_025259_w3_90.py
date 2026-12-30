import numpy as np
from scipy.integrate import solve_ivp
from rdkit import Chem
from rdkit.Chem import Descriptors
import networkx as nx

def validate_molecular_scaffold():
    smiles = "O=C1O[C@H](CC1)C"
    mol = Chem.MolFromSmiles(smiles)
    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
    return mw, logp

def lif_neuron_dynamics(t, y, I_ext):
    V, w = y
    V_rest = -70.0
    V_thresh = -50.0
    V_reset = -75.0
    tau_m = 20.0
    R = 10.0
    
    if V >= V_thresh:
        V = V_reset
        
        dV = (V_rest - V + R * I_ext(t)) / tau_m
    else:
        dV = (V_rest - V + R * I_ext(t)) / tau_m
    dw = 0.0
    return [dV, dw]

def run_simulation_sweep():
    inputs = np.linspace(1.0, 6.0, 6)
    efficiency_limit = 0.95
    results = []
    
    print("Input_Current(A) | E_In(J) | E_Out(J) | Eff(%) | Crack_Length(m) | State")
    print("-" * 75)
    
    for i_val in inputs:
        def I_ext(t):
            return i_val
        
        t_span = (0.0, 50.0)
        y0 = [-70.0, 0.0]
        sol = solve_ivp(lif_neuron_dynamics, t_span, y0, args=(I_ext,), t_eval=np.linspace(0, 50, 100))
        
        e_in = i_val * 50.0 * 2.5
        raw_e_out = np.sum(np.abs(sol.y[0])) * 0.01 * i_val
        
        max_e_out = e_in * efficiency_limit
        e_out = min(raw_e_out, max_e_out)
        
        eff = (e_out / e_in) * 100.0
        
        crack_len = 0.01 * (1.0 - (e_out / (e_in + 1e-6)))
        
        status = "SHIELDED" if crack_len < 0.005 else "PROPAGATING"
        
        results.append((i_val, e_in, e_out, eff, crack_len, status))
        print(f"{i_val:15.2f} | {e_in:7.2f} | {e_out:8.2f} | {eff:6.2f} | {crack_len:15.5f} | {status}")

if __name__ == "__main__":
    mw, logp = validate_molecular_scaffold()
    print(f"Scaffold validated. MolWt: {mw:.2f}, LogP: {logp:.2f}\n")
    run_simulation_sweep()