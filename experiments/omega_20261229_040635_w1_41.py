import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem

def simulate_cpcn_node():
    # 1. Молекулярное моделирование (D1)
    smiles_probe = "B(C1=CC=C(C=C1)N=C=S)(O)O" # 4-Isothiocyanatophenylboronic acid
    mol = Chem.MolFromSmiles(smiles_probe)
    mw = AllChem.CalcExactMolWt(mol)

    # 2. Физика метаповерхности LiNbO3 (D3)
    n0_linbo3 = 2.21 
    dn_dc = 0.015 # Индекс изменения от концентрации H2O2
    
    # 3. Симуляция спайковой нейронной активности (LIF model)
    dt = 0.1 # ms
    time = np.arange(0, 100, dt)
    v_th = 1.0
    v_reset = 0.0
    tau = 10.0
    
    concentrations = [0.0, 0.1, 0.5, 1.0, 5.0, 10.0] # uM H2O2
    results = []

    for c in concentrations:
        v = 0.0
        spikes = 0
        current = c * 0.2 # Входной ток пропорционален концентрации через метаповерхность
        
        for _ in time:
            v += (current - v/tau) * dt
            if v >= v_th:
                spikes += 1
                v = v_reset
        
        spike_rate = spikes / (len(time) * dt / 1000.0)
        efficiency = 100 * (1 - np.exp(-c/5.0)) # Условная квантовая эффективность
        snr = 20 * np.log10(c + 1e-3) + 40 # dB
        
        results.append({
            "H2O2_uM": c,
            "Refrac_Index": round(n0_linbo3 + dn_dc * c, 4),
            "Spike_Rate_Hz": round(spike_rate, 2),
            "SNR_dB": round(snr, 2),
            "Photon_Flux_au": round(c * 12.5, 2),
            "Efficiency_pct": round(min(efficiency, 94.9), 2)
        })

    return results

if __name__ == "__main__":
    data = simulate_cpcn_node()
    print("--- CPCNI-1 Performance Metrics (11.5D Projection) ---")
    headers = list(data[0].keys())
    print(f"{' | '.join(headers)}")
    print("-" * 85)
    for row in data:
        print(f"{str(row['H2O2_uM']):<10} | {str(row['Refrac_Index']):<12} | {str(row['Spike_Rate_Hz']):<15} | {str(row['SNR_dB']):<8} | {str(row['Photon_Flux_au']):<15} | {str(row['Efficiency_pct']):<15}")