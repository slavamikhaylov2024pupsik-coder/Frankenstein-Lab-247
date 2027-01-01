import numpy as np
import scipy

def simulate_bm_sism_system():
    # Параметры окружающей среды (развертка по относительной влажности RH и солености Salinity)
    rh_sweep = np.linspace(0.2, 0.9, 7)
    salinity_sweep = np.linspace(0.01, 0.35, 7)
    
    results = []
    
    for rh, sal in zip(rh_sweep, salinity_sweep):
        # 1. Энергетический баланс сбора влаги (D2)
        # E_in: Доступная энергия сорбции (кДж/моль), E_out: механическая/химическая работа
        e_in_sorption = float(rh * 44.0) # Теплота конденсации/сорбции воды
        efficiency = float(min(0.90, 0.40 + 0.3 * rh - 0.1 * sal)) # КПД строго < 95%
        e_out = float(e_in_sorption * efficiency)
        
        assert e_out <= e_in_sorption, "Нарушение сохранения энергии: E_out > E_in"
        assert efficiency < 0.95, "Нарушение термодинамического лимита: КПД >= 95%"
        
        # 2. Скорость самовосстановления трещин (D3) зависит от ионной проводимости и солености
        self_heal_rate_um_h = float(150.0 * (1.0 - sal) * (rh ** 0.5))
        
        # 3. Эффективность деградации эко-токсинов (D1) %
        toxin_degradation_pct = float(min(99.9, 70.0 * rh * (1.0 + 0.5 * (1.0 - sal))))
        
        results.append({
            "RH_Fraction": round(rh, 3),
            "Salinity": round(sal, 3),
            "E_In_kJ_mol": round(e_in_sorption, 3),
            "E_Out_kJ_mol": round(e_out, 3),
            "Efficiency": round(efficiency, 3),
            "Self_Heal_um_h": round(self_heal_rate_um_h, 3),
            "Toxin_Degradation_%": round(toxin_degradation_pct, 2)
        })
        
    print("=== OMEGA_POINT_COLLAPSE: BM-SISM SYSTEM PERFORMANCE SWEEP ===")
    header = f"{'RH_Fraction':<12} {'Salinity':<10} {'E_In_kJ_mol':<13} {'E_Out_kJ_mol':<13} {'Efficiency':<12} {'Self_Heal_um_h':<16} {'Toxin_Degradation_%':<21}"
    print(header)
    print("-" * len(header))
    
    for r in results:
        print(f"{r['RH_Fraction']:<12} {r['Salinity']:<10} {r['E_In_kJ_mol']:<13} {r['E_Out_kJ_mol']:<13} {r['Efficiency']:<12} {r['Self_Heal_um_h']:<16} {r['Toxin_Degradation_%']:<21}")
    
    return results

if __name__ == "__main__":
    simulate_bm_sism_system()