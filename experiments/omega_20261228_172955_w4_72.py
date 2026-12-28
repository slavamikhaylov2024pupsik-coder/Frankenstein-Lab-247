import numpy as np
from scipy.signal import butter, lfilter

def simulate_meta_fabric_efficiency(curvature_radius):
    base_efficiency = 0.94
    dispersion_loss = 0.05 * np.exp(-curvature_radius / 5.0)
    return base_efficiency - dispersion_loss

def get_synaptic_response():
    radii = [2.0, 4.0, 6.0, 8.0, 10.0, 12.0]
    header = f"{'Curvature':<12} | {'Dispersion':<12} | {'Efficiency':<12} | {'Jitter':<10} | {'Gain':<8}"
    print(header)
    print("-" * len(header))
    
    for r in radii:
        eff = simulate_meta_fabric_efficiency(r)
        disp = round(1/r * 10, 3)
        jitter = round(0.5 + (1/r), 3)
        gain = round(1.0 + (r/10), 2)
        print(f"{r:<12} | {disp:<12} | {round(eff, 4):<12} | {jitter:<10} | {gain:<8}")

get_synaptic_response()

scaffold_smiles = "c1ccc(cc1)Nc2ccc(cc2)N"
print(f"\nScaffold_Material_SMILES: {scaffold_smiles}")