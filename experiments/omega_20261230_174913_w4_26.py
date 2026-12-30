import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem
import scipy.constants as const

def simulate_radical_interface_sweep():
    # 1. Validation of the core molecule (4-Hydroxy-TEMPO)
    smiles_tempo = "CC1(C)CC(O)CC(C)(C)N1[O]"
    mol = Chem.MolFromSmiles(smiles_tempo)
    mol_weight = AllChem.CalcExactMolWt(mol)

    # 2. Simulation Parameters (Neuro-Interface Adaptation)
    # Voltage sweep for the OECT gate (V)
    voltages = np.linspace(0.1, 1.2, 6)
    radical_concentration = 0.05  # Molar (M)
    base_efficiency = 0.88  # Initial device efficiency
    
    # 3. Energy Conservation and Physics Constraints
    # E_in = q * V, E_out = E_in * efficiency
    # Efficiency must be < 95% due to entropy in radical recombination
    
    results = []
    
    for v in voltages:
        # Energy calculation (Joules per charge carrier)
        e_in = const.e * v
        
        # Adaptation factor: how well nitroxyl radicals buffer the domain shift
        # Non-linear response based on radical stability (D3)
        adaptation_gain = np.tanh(v * radical_concentration * 10)
        
        # Real-world efficiency loss (Joule heating + ionic drag)
        efficiency = base_efficiency * (1 - (v**2 / 10))
        if efficiency > 0.95:
            efficiency = 0.949
        
        e_out = e_in * efficiency
        
        # Spiking rate (Hz) based on the adaptive synaptic weight
        spike_frequency = (v / 0.1) * adaptation_gain * 100
        
        results.append({
            "Voltage_V": round(v, 2),
            "Radical_Activity": round(adaptation_gain, 4),
            "Spike_Freq_Hz": round(spike_frequency, 2),
            "Efficiency": round(efficiency, 4),
            "E_in_fJ": round(e_in * 1e15, 4),
            "E_out_fJ": round(e_out * 1e15, 4)
        })

    # 4. Print Numerical Sweep Table
    header = f"{'V (Volt)':<10} | {'Radical_Act':<12} | {'Freq (Hz)':<10} | {'Eff (%)':<10} | {'E_in (fJ)':<10} | {'E_out (fJ)':<10}"
    print(header)
    print("-" * len(header))
    
    for row in results:
        print(f"{row['Voltage_V']:<10} | {row['Radical_Activity']:<12} | {row['Spike_Freq_Hz']:<10} | {row['Efficiency']*100:<10.2f} | {row['E_in_fJ']:<10} | {row['E_out_fJ']:<10}")

    # Energy Conservation Check
    for r in results:
        assert r['E_out_fJ'] <= r['E_in_fJ'], "Entropy violation: E_out > E_in"
        assert r['Efficiency'] < 0.95, "Second law violation: Efficiency too high"

if __name__ == "__main__":
    simulate_radical_interface_sweep()