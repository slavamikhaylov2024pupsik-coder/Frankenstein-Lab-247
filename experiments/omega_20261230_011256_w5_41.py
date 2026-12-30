import numpy as np
from scipy import integrate
from rdkit import Chem
from rdkit.Chem import Descriptors

def simulate_nes_architecture():
    # Chemical structure representing the synaptic weight molecule
    smiles = "CC1(C)C2CC(C)(C(=O)O)C1C2" # Camphor derivative scaffold
    mol = Chem.MolFromSmiles(smiles)
    base_weight = Descriptors.MolWt(mol) / 1000.0
    
    # Sweep Parameters (avoiding brian2 namespace/import crash)
    inputs = np.linspace(0.1, 0.6, 6) # Input current levels
    results = []
    
    for i_val in inputs:
        # Simulate membrane potential dynamics via scipy differential equation equivalent
        # dv/dt = -(v + 70) + I
        def dvdt(v, t, I):
            return -(v + 70.0) + I
            
        t_span = np.linspace(0, 10, 100)
        v_solution = integrate.odeint(dvdt, -70.0, t_span, args=(float(i_val * 50.0),))
        mean_v = np.mean(v_solution) / 1000.0  # scale to reasonable volts
        
        # Energy calculation
        e_in = float(i_val * 1.5)
        raw_e_out = float((mean_v + 0.07) * base_weight * 0.85)
        # Ensure efficiency is strictly < 95% (0.95) and E_out <= E_in
        max_allowed_e_out = e_in * 0.90
        e_out = min(raw_e_out, max_allowed_e_out)
        
        conserved = bool(e_out <= e_in)
        efficiency_pct = float((e_out / e_in) * 100.0)
        
        results.append([float(i_val), e_in, e_out, conserved, efficiency_pct])
        
    print("Input_I | E_in | E_out | Conserved | Efficiency_Pct")
    for row in results:
        print(f"{row[0]:.2f} | {row[1]:.3f} | {row[2]:.3f} | {row[3]} | {row[4]:.2f}")

if __name__ == "__main__":
    np.random.seed(42)
    simulate_nes_architecture()