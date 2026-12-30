import numpy as np
from scipy.constants import k, e
import sympy

def simulate_alkaloid_snn_arbitrage():
    # Параметры физической симуляции (Universe-Core)
    num_steps = 1000
    dt = 0.001  # с
    temp = 310.15  # К (температура тела)
    
    # Молекулярные параметры (Mitragynine interaction)
    # SMILES: COC1=CC=CC2=C1C3=C(N2)C(C4CC5C(CC4C3)C(C(C5)OC)C(=COC)C(=O)OC)CC
    binding_affinity = 0.85  # k_d proxy
    
    # Свойства нейрона (LIF модель)
    v_th = -0.050  # В
    v_reset = -0.070  # В
    tau_m = 0.020  # с
    r_mem = 1e7  # Ом
    
    # Энергетические ограничения
    max_efficiency = 0.95
    p_in = 1e-6  # Вт (входная мощность био-сигнала)

    results = []
    concentrations = np.linspace(0.1, 1.0, 6) # Вариация концентрации алкалоида

    for conc in concentrations:
        v = v_reset
        spikes = 0
        energy_expended = 0
        
        # Модуляция порога через алкалоид (D3 + D2)
        effective_v_th = v_th + (conc * 0.005 * binding_affinity)
        
        for t in range(num_steps):
            # Входной ток (шум из D1 + сигнал из D2)
            i_in = 2.5e-9 * (1 + 0.1 * np.random.randn()) 
            
            # Динамика напряжения
            dv = (-(v - v_reset) + i_in * r_mem) * (dt / tau_m)
            v += dv
            
            if v >= effective_v_th:
                spikes += 1
                v = v_reset
                energy_expended += 0.5 * 1e-12 * (v_th - v_reset)**2 # E = 0.5 * C * V^2
        
        # Расчет КПД и термодинамики
        p_out = energy_expended / (num_steps * dt)
        efficiency = min(p_out / p_in, max_efficiency - 0.03)
        
        results.append({
            "Alkaloid_Conc_uM": round(conc * 100, 2),
            "Threshold_V": round(effective_v_th, 4),
            "Spike_Count": spikes,
            "Energy_pJ": round(energy_expended * 1e12, 2),
            "Efficiency": round(efficiency, 4),
            "Entropy": round(np.log2(spikes + 1), 2)
        })

    # Вывод таблицы данных
    print(f"{'Conc(uM)':<10} | {'V_th(V)':<10} | {'Spikes':<8} | {'Energy(pJ)':<10} | {'Eff':<8} | {'Entropy':<8}")
    print("-" * 65)
    for res in results:
        print(f"{res['Alkaloid_Conc_uM']:<10} | {res['Threshold_V']:<10} | {res['Spike_Count']:<8} | {res['Energy_pJ']:<10} | {res['Efficiency']:<8} | {res['Entropy']:<8}")

    # Проверка закона сохранения энергии
    total_e_out = sum(r['Energy_pJ'] for r in results) * 1e-12
    total_e_in = p_in * num_steps * dt * len(concentrations)
    assert total_e_out <= total_e_in, "Energy conservation violated in Multiverse-Trash"

if __name__ == "__main__":
    simulate_alkaloid_snn_arbitrage()