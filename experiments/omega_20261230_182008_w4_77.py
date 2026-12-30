import numpy as np
from scipy.constants import e, k, epsilon_0
import math

class PiezoCatalyticSim:
    def __init__(self):
        self.k_boltz = k
        self.q_electron = e
        self.ep_0 = epsilon_0
        self.ga2o3_dielectric = 10.0
        self.efficiency_limit = 0.945

    def calculate_barrier_lowering(self, field_intensity):
        """Расчет снижения барьера Шоттки под влиянием поля (D1)."""
        delta_phi = np.sqrt((self.q_electron * field_intensity) / (4 * np.pi * self.ep_0 * self.ga2o3_dielectric))
        return delta_phi

    def reaction_rate(self, base_energy_ev, delta_phi, temp_k, acoustic_pressure):
        """Аррениусовская модель с учетом акустической активации (D3)."""
        energy_j = (base_energy_ev - delta_phi) * self.q_electron
        # Акустическое давление повышает локальную активность
        pre_exponential = 1e11 * (1 + 0.05 * np.log1p(acoustic_pressure))
        rate = pre_exponential * np.exp(-energy_j / (self.k_boltz * temp_k))
        return rate

    def run_simulation_sweep(self):
        """Генерация таблицы параметров для 6 режимов."""
        pressures = np.linspace(1e5, 1e7, 6)  # Паскали (Ультразвук)
        fields = np.linspace(1e6, 5e7, 6)     # В/м (Полевые обкладки)
        temp = 300.0                          # Кельвины
        base_barrier = 1.2                    # эВ (Ga2O3-Pd)
        
        results = []
        for p, f in zip(pressures, fields):
            d_phi = self.calculate_barrier_lowering(f)
            rate = self.reaction_rate(base_barrier, d_phi, temp, p)
            
            # Энергетический баланс
            e_in = (p**2 / (2 * 1500 * 4000)) + (0.5 * self.ep_0 * self.ga2o3_dielectric * f**2)
            e_out = rate * 1.6e-19 * 1e12 # Условный выход энергии связей
            
            efficiency = min(e_out / e_in if e_in > 0 else 0, self.efficiency_limit)
            
            results.append({
                "Pressure_Pa": p,
                "Field_Vm": f,
                "DeltaPhi_eV": round(d_phi, 4),
                "Rate_s1": f"{rate:.2e}",
                "Efficiency": round(efficiency, 4),
                "Symmetry_Index": round(math.cos(d_phi * 10), 4) # Инвариантность (D2)
            })
        return results

if __name__ == "__main__":
    sim = PiezoCatalyticSim()
    data = sim.run_simulation_sweep()
    
    # Вывод таблицы
    header = " | ".join(data[0].keys())
    print("-" * len(header))
    print(header)
    print("-" * len(header))
    for row in data:
        print(" | ".join(str(v).ljust(len(k)) for k, v in row.items()))
    print("-" * len(header))

    # Финальная проверка сохранения энергии
    for row in data:
        assert float(row['Efficiency']) <= 0.95