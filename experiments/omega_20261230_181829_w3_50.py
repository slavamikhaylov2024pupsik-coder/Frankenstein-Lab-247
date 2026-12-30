import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
import scipy.constants as const

def simulate_pfas_degradation():
    # 1. Molecular Setup (PFOA)
    pfoa_smiles = "OC(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F"
    mol = Chem.MolFromSmiles(pfoa_smiles)
    mol_weight = Descriptors.MolWt(mol)
    cf_bond_energy_kj_mol = 485.0  # Energy to break C-F bond
    num_cf_bonds = pfoa_smiles.count('F')
    
    # 2. Physics Parameters (D3 context)
    # Cobalt nanowire properties
    curie_temp_k = 1388.0 
    k_boltzmann = const.k
    avogadro = const.Avogadro
    
    # 3. Sweep Parameters: Temperature Gradient (K/micrometer)
    temp_gradients = np.array([5, 10, 20, 40, 80, 100])
    results = []

    for grad in temp_gradients:
        # Energy provided by domain wall motion induced by grad T
        # E_in = thermal gradient energy flux through the cross-section
        # Simplified model: E_effective = alpha * grad_T * delta_x
        # where alpha is a coupling constant (spin-transfer torque coefficient)
        alpha = 1.5e-23  # J/(K/um) - effective coupling
        interaction_length_um = 0.02 # 20nm interaction zone
        
        e_spin_spike_j = alpha * grad * interaction_length_um
        e_spike_kj_mol = (e_spin_spike_j * avogadro) / 1000.0
        
        # Efficiency constraint: E_out <= E_in and efficiency < 95%
        # Degradation probability based on Boltzman-like distribution
        # Prob = exp(-E_bond / E_spike)
        if e_spike_kj_mol > 0:
            prob_degradation = np.exp(-cf_bond_energy_kj_mol / (e_spike_kj_mol + 1e-9))
        else:
            prob_degradation = 0.0
            
        efficiency = min(0.94, prob_degradation * 0.85) # Enforcement of < 95%
        
        # Energy Conservation Check
        e_out = e_spike_kj_mol * efficiency
        e_in = e_spike_kj_mol
        
        results.append({
            "Grad_T_K_um": grad,
            "Spike_Energy_kJ_mol": round(e_spike_kj_mol, 4),
            "Degradation_Prob": round(prob_degradation, 6),
            "System_Efficiency": round(efficiency, 4),
            "Energy_In_J": f"{e_in/avogadro*1000:.2e}",
            "Energy_Out_J": f"{e_out/avogadro*1000:.2e}"
        })

    # Print Sweep Table
    header = "Grad_T | Spike_E (kJ/mol) | Prob_Degrad | Efficiency | E_In (J) | E_Out (J)"
    print(header)
    print("-" * len(header))
    for r in results:
        print(f"{r['Grad_T_K_um']:<6} | {r['Spike_Energy_kJ_mol']:<16} | {r['Degradation_Prob']:<11} | {r['System_Efficiency']:<10} | {r['Energy_In_J']:<8} | {r['Energy_Out_J']}")

if __name__ == "__main__":
    simulate_pfas_degradation()