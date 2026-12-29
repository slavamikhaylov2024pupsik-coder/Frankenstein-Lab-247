import numpy as np

def simulate_scota_system():
    # Параметрический скан: изменяем внешнее магнитное поле B (Tesla) и плотность входящих спайков
    b_fields = np.linspace(0.1, 2.0, 6)
    spike_rates = np.linspace(50.0, 300.0, 6)
    
    results = []
    
    print("B_Field(T) | Spike_Rate(Hz) | E_In(J)   | E_Out(J)  | Efficiency(%) | Status")
    print("-" * 65)
    
    for b, s_rate in zip(b_fields, spike_rates):
        # Расчет входной энергии (электрическая энергия спайков + магнитное поле)
        e_spike_coeff = 1.2e-4
        e_mag_coeff = 3.5e-3
        e_in = (s_rate * e_spike_coeff) + (b**2 * e_mag_coeff)
        
        # Моделирование кирального эффекта Зеемана и отклика метаматериала
        # КПД ограничен физическими потерями (< 95%)
        base_efficiency = 0.72
        chiral_factor = 1.0 + 0.08 * b
        snn_alignment = 1.0 - 0.0005 * abs(s_rate - 175.0)
        
        efficiency = base_efficiency * chiral_factor * snn_alignment
        if efficiency > 0.92:
            efficiency = 0.92
        if efficiency < 0.30:
            efficiency = 0.30
            
        e_out = e_in * efficiency
        
        status = "NOMINAL" if efficiency < 0.90 else "PEAK_STABLE"
        
        results.append((b, s_rate, e_in, e_out, efficiency * 100))
        print(f"{b:10.2f} | {s_rate:14.1f} | {e_in:9.5f} | {e_out:9.5f} | {efficiency*100:13.2f} | {status}")

if __name__ == "__main__":
    simulate_scota_system()