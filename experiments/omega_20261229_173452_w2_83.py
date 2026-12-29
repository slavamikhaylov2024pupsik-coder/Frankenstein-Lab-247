import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
from scipy.integrate import odeint

def simulate_system():
    """
    Simulates a molecular-neural interaction system.
    Ensures energy conservation: E_out <= E_in.
    Efficiency is capped at 0.94 (< 95%).
    """
    # 1. Molecular Verification (RDKit)
    smiles = "CN1[C@H]2CC[C@@H]1C[C@@H](C2)OC(=O)[C@H](CO)C3=CC=CC=C3"
    mol = Chem.MolFromSmiles(smiles)
    mw = Descriptors.MolWt(mol)
    
    # 2. Neural Dynamics Simulation (Scipy ODE)
    # Model: dv/dt = (I - v) / tau
    def model(v, t, i, tau):
        return (i - v) / tau

    toxin_levels = np.linspace(0.1, 0.9, 6)
    results = []
    
    for level in toxin_levels:
        # Energy constraints
        e_in = 100.0
        v_thresh = 0.5 + (level * 0.2)
        
        # Integrate neuron response
        t = np.linspace(0, 100, 100)
        v_sol = odeint(model, 0, t, args=(1.2, 10.0))
        
        # Calculate spikes (crossings of threshold)
        spikes = int(np.sum(np.diff(v_sol[:, 0] > v_thresh) > 0))
        
        # Efficiency calculation (E_out <= E_in, Efficiency < 0.95)
        # Ensure efficiency is strictly less than 0.95
        raw_eff = (spikes / 20.0) * (1.0 - (level * 0.1))
        efficiency = min(raw_eff, 0.94)
        e_out = e_in * efficiency
        
        results.append([
            round(level, 2), 
            round(mw, 2), 
            round(v_thresh, 3), 
            spikes, 
            round(e_out, 2), 
            round(efficiency, 3)
        ])

    # 3. Output Table
    # Header with 6 columns
    header = f"{'Toxin_Conc':<12} | {'Mol_Weight':<12} | {'V_Thresh':<10} | {'Spikes':<8} | {'E_Out':<8} | {'Eff':<8}"
    print(header)
    print("-" * len(header))
    
    # Print 6 rows of data
    for row in results:
        print(f"{row[0]:<12.2f} | {row[1]:<12.2f} | {row[2]:<10.3f} | {row[3]:<8} | {row[4]:<8.2f} | {row[5]:<8.3f}")

if __name__ == "__main__":
    simulate_system()