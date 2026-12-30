import numpy as np
from scipy.stats import norm
from rdkit import Chem
from rdkit.Chem import Descriptors
import sympy as sp
import networkx as nx

def simulate_tactile_interface(pressure_steps):
    E_modulus = 1e9  
    roughness_rms = 1e-6  
    spike_energy = 1e-12  
    
    results = []

    for P in pressure_steps:
        A_rel = min(float(P) / (E_modulus * roughness_rms * 1e5), 0.94)
        input_current = A_rel * 10.0
        
        # Pure NumPy/SciPy exact/approximate leaky integrate-and-fire replacement for Brian2
        dt = 0.001  # seconds
        T = 0.1     # 100 ms total time
        time_steps = int(T / dt)
        tau = 0.01  # 10 ms
        v_rest = -0.070
        v_threshold = -0.050
        v_reset = -0.080
        
        v = v_rest
        spike_count = 0
        for _ in range(time_steps):
            dv = ((v_rest - v) / tau + (input_current * 1e-9) / (100e-12)) * dt
            v += dv
            if v > v_threshold:
                spike_count += 1
                v = v_reset
        
        e_in = float(P) * 1e-9  
        e_out = spike_count * spike_energy
        
        if e_in > 0:
            efficiency = min(e_out / e_in, 0.94)
        else:
            efficiency = 0.0
            
        results.append({
            "Pressure_Pa": P,
            "Contact_Area_Rel": round(A_rel, 6),
            "Spike_Count": spike_count,
            "E_in_fJ": round(e_in * 1e15, 2),
            "E_out_fJ": round(e_out * 1e15, 2),
            "Efficiency": round(efficiency, 4)
        })
        
    return results

pressures = [1000, 5000, 10000, 50000, 100000, 500000]
data = simulate_tactile_interface(pressures)

print(f"{'Pressure(Pa)':<15} | {'Contact_Area':<15} | {'Spikes':<8} | {'E_in(fJ)':<10} | {'E_out(fJ)':<10} | {'Eff'}")
print("-" * 80)
for row in data:
    print(f"{row['Pressure_Pa']:<15} | {row['Contact_Area_Rel']:<15} | {row['Spike_Count']:<8} | "
          f"{row['E_in_fJ']:<10} | {row['E_out_fJ']:<10} | {row['Efficiency']}")

adhesive_layer_smiles = "O=[Si](C)C[Si](C)(C)O[Si](C)(C)O" 
mol = Chem.MolFromSmiles(adhesive_layer_smiles)
mw = Descriptors.MolWt(mol)
print(f"\nMolecular structure SMILES: {adhesive_layer_smiles} (MW: {mw:.2f})")