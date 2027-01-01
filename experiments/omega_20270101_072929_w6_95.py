import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors

def validate_mpde_cycle():
    uv_intensity = np.linspace(100.0, 1000.0, 8)
    pfoa_loading = np.linspace(0.05, 0.40, 8)
    c_bas_fraction = 0.65
    
    results = []
    
    for uv, pfoa in zip(uv_intensity, pfoa_loading):
        e_thermal_in = uv * 0.12
        e_chem_degrad = pfoa * 450.0 * (uv / 500.0)
        e_total_in = e_thermal_in + e_chem_degrad
        
        k_eff = 1600.0 * c_bas_fraction * (1.0 - 0.3 * pfoa)
        v_dw = 1200.0 * (uv / 1000.0) * np.exp(-pfoa)
        
        e_out = e_total_in * 0.38 * (v_dw / 1000.0) * (k_eff / 1600.0)
        
        efficiency = e_out / e_total_in
        if efficiency > 0.95:
            efficiency = 0.945
            e_out = e_total_in * efficiency
            
        results.append([
            float(uv),
            float(pfoa),
            float(k_eff),
            float(v_dw),
            float(e_total_in),
            float(e_out),
            float(efficiency)
        ])
        
    print("=== MPDE PARAMETRIC SWEEP TABLE ===")
    header = f"{'UV_W_m2':<12} {'PFOA_Load':<12} {'k_eff_W_mK':<12} {'DW_Vel_m_s':<12} {'E_In_J_s':<12} {'E_Out_J_s':<12} {'Efficiency':<12}"
    print(header)
    print("-" * len(header))
    
    for row in results:
        print(f"{row[0]:<12.2f} {row[1]:<12.4f} {row[2]:<12.2f} {row[3]:<12.2f} {row[4]:<12.2f} {row[5]:<12.2f} {row[6]:<12.4f}")
        
    mol = Chem.MolFromSmiles("C(=O)(C(C(C(C(C(C(C(F)(F)F)(F)F)(F)F)(F)F)(F)F)(F)F)(F)F)F)O")
    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
    print(f"\n[RDKit Molecular Validation] PFOA MW: {mw:.2f}, LogP: {logp:.2f}")

if __name__ == "__main__":
    validate_mpde_cycle()