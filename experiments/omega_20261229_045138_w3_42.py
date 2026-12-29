import numpy as np
from rdkit import Chem

def simulate_filtration():
    pfoa_smiles = "OC(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F"
    genx_smiles = "CC(F)(C(=O)O)OC(F)(F)C(F)(F)F"
    
    mol_pfoa = Chem.MolFromSmiles(pfoa_smiles)
    mol_genx = Chem.MolFromSmiles(genx_smiles)
    
    stages = ["Algal-Alpha", "Algal-Beta", "Spectro-Gamma", "Fractal-Delta", "Bio-Epsilon", "Final-Zeta"]
    pore_sizes = [50, 20, 10, 5, 1, 0.2]
    flow_rates = [100, 85, 60, 40, 20, 10]
    initial_pfas = 500.0
    
    results = []
    current_conc = initial_pfas
    
    for i in range(len(stages)):
        k = 15.0
        efficiency = (1 - np.exp(-k * (1/pore_sizes[i]))) * 0.92
        removed = current_conc * efficiency
        current_conc -= removed
        binding_energy = -1.5 * (6 - i) - 5.2
        
        results.append({
            "Stage": stages[i],
            "Pore_Size_um": pore_sizes[i],
            "Flow_L_h": flow_rates[i],
            "PFAS_Conc_ugL": round(current_conc, 3),
            "Efficiency_Pct": round(efficiency * 100, 2),
            "Binding_Energy": round(binding_energy, 2)
        })

    print(f"--- Валидация молекул ---")
    print(f"PFOA Atoms: {mol_pfoa.GetNumAtoms()}")
    print(f"GenX Atoms: {mol_genx.GetNumAtoms()}")
    print("\n--- Результаты работы FBSS-1 ---")
    
    header = f"{'Stage':<15} {'Pore_Size_um':<14} {'Flow_L_h':<10} {'PFAS_Conc':<12} {'Eff_%':<8} {'Binding_E':<10}"
    print(header)
    print("-" * len(header))
    for row in results:
        print(f"{row['Stage']:<15} {row['Pore_Size_um']:<14} {row['Flow_L_h']:<10} {row['PFAS_Conc_ugL']:<12} {row['Efficiency_Pct']:<8} {row['Binding_Energy']:<10}")

if __name__ == "__main__":
    simulate_filtration()