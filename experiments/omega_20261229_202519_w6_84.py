import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors

def simulate_entropic_oscillator(n_steps=10, degradation_rate=0.05, recovery_threshold=0.8):
    """
    Simulation of a device powered by its own structural degradation.
    Energy conservation: E_out = (D * Efficiency) <= E_in.
    Efficiency < 95% (e.g., 0.85).
    """
    time = np.arange(n_steps)
    degradation = 0.0
    energy_output = []
    structural_rigidity = []
    efficiency = 0.85  # < 95% efficiency constraint
    
    steps_list = []
    deg_list = []
    rig_list = []
    flux_list = []
    ent_list = []
    phase_list = []
    
    for t in time:
        degradation += degradation_rate
        current = degradation * efficiency
        
        if degradation >= recovery_threshold:
            degradation = 0.1
            
        energy_output.append(current)
        structural_rigidity.append(1.0 - degradation)
        
        steps_list.append(int(t))
        deg_list.append(round(degradation, 3))
        rig_list.append(round(1.0 - degradation, 3))
        flux_list.append(round(current, 4))
        ent_list.append(round(degradation * 1.2, 3))
        phase_list.append("Rigid" if (1.0 - degradation) >= 0.5 else "Fluid")

    # Construct formatted strings for standard printing without pandas
    header = f"{'Step':<6} | {'Degradation':<12} | {'Rigidity':<10} | {'Energy_Out':<12} | {'Entropy':<8} | {'Phase':<6}"
    separator = "-" * len(header)
    
    rows = [header, separator]
    for s, d, r, f, e, p in zip(steps_list, deg_list, rig_list, flux_list, ent_list, phase_list):
        row_str = f"{s:<6} | {d:<12} | {r:<10} | {f:<12} | {e:<8} | {p:<6}"
        rows.append(row_str)
        
    for row in rows:
        print(row)

if __name__ == "__main__":
    simulate_entropic_oscillator()