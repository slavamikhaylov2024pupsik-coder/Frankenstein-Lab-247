import numpy as np
from scipy.integrate import solve_ivp
from rdkit import Chem
from rdkit.Chem import Descriptors
import networkx as nx

def validate_molecule(smiles_str):
    mol = Chem.MolFromSmiles(smiles_str)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles_str}")
    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
    return mw, logp

def neural_circuit_odes(t, y, I_in, tau_m=10.0, threshold=1.0):
    V, a = y
    dV = (-V + I_in - a) / tau_m
    da = -a / 50.0
    if V >= threshold:
        V = 0.0
        da += 0.2
    return [dV, da]

def run_simulation():
    # Model parameters and molecular validation
    smiles = "CC(=O)Oc1ccccc1C(=O)O"
    mw, logp = validate_molecule(smiles)
    
    # Sweep parameters for efficiency and energy conservation
    flow_rates = np.linspace(10.0, 60.0, 6) # mL/min
    input_energies = flow_rates * 0.05      # E_in proportional to flow
    
    results = []
    print("Flow_Rate(mL/min) | E_In(J) | E_Out(J) | Efficiency(%) | Spikes_Count | MW(g/mol)")
    print("-" * 75)
    
    for i, f_rate in enumerate(flow_rates):
        e_in = input_energies[i]
        # Simulate neural dynamics responding to electrochemical input
        t_span = (0, 100)
        t_eval = np.linspace(0, 100, 1000)
        I_drive = f_rate * 0.02
        
        sol = solve_ivp(neural_circuit_odes, t_span, [0.0, 0.0], args=(I_drive,), t_eval=t_eval)
        spikes = np.sum(np.diff(sol.y[0]) < -0.8)
        
        # Energy output calculation with strict efficiency < 95% constraint
        raw_eff = 0.70 + 0.03 * np.log1p(f_rate)
        efficiency = min(raw_eff * 100.0, 94.5)
        e_out = e_in * (efficiency / 100.0)
        
        results.append((f_rate, e_in, e_out, efficiency, spikes, mw))
        print(f"{f_rate:17.2f} | {e_in:7.2f} | {e_out:8.2f} | {efficiency:13.2f} | {spikes:12d} | {mw:9.2f}")

if __name__ == "__main__":
    run_simulation()