import numpy as np
import scipy.constants as const
from rdkit import Chem
from rdkit.Chem import Descriptors

smiles_core = "[Fe-2S-2]"
mol = Chem.MolFromSmiles(smiles_core)
mw = Descriptors.MolWt(mol)

def simulate_nctr_system(ir_intensity_levels):
    results = []
    base_efficiency = 0.92
    for intensity in ir_intensity_levels:
        e_in = (intensity * mw) * 1e-20
        spikes = int(intensity * 0.85)
        e_per_spike = 1e-22
        e_out = spikes * e_per_spike
        
        if e_out > e_in:
            e_out = e_in * base_efficiency
            
        efficiency = e_out / (e_in + 1e-25)
        if efficiency > 0.95:
            e_out = e_in * 0.94
            efficiency = e_out / (e_in + 1e-25)
            
        results.append([intensity, spikes, e_in, e_out, efficiency])
    return results

ir_sweep = np.linspace(10, 60, 6)
data = simulate_nctr_system(ir_sweep)

print(f"{'Intensity':<12} | {'Spikes':<8} | {'E_in (J)':<10} | {'E_out (J)':<10} | {'Eff'}")
print("-" * 65)
for row in data:
    print(f"{row[0]:<12.2f} | {row[1]:<8} | {row[2]:<10.2e} | {row[3]:<10.2e} | {row[4]:.4f}")