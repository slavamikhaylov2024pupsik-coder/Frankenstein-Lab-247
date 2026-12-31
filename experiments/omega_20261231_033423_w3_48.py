import numpy as np
import scipy.constants as const

class MagnetoTopologicalHarvester:
    def __init__(self, num_triangles: int, base_freq: float):
        self.N = num_triangles
        self.freq = base_freq
        self.mu_energy = 1.0  # Базовая энергия фрустрированного треугольника
        self.efficiency = 0.88  # КПД < 0.95

    def simulate_sweep(self, b_fields: np.ndarray) -> tuple:
        """
        Проводит симуляцию отклика MTEH при изменении внешнего магнитного поля.
        Учитывает удвоение стоимости свободных вихрей при аннежированных связях.
        """
        outputs = []
        in_powers = []
        
        for b in b_fields:
            # Входная мощность магнитного поля (пропорциональна B^2, с учетом ориентации 45 градусов)
            p_in = (b ** 2) / (2 * const.mu_0) * np.cos(np.pi / 4)
            
            # Плотность свободных вихрей зависит от термической активации и магнитного поля
            free_vortices = self.N * np.exp(-self.mu_energy / (1.0 + abs(b)))
            
            # Энергетический барьер удваивается при аннежировании связей (статья D3)
            annealed_cost = 2.0 * self.mu_energy * free_vortices
            
            # Выходная электрическая мощность с учетом ограничения КПД
            p_out = max(0.0, (p_in - annealed_cost * 1e-6)) * self.efficiency
            
            # Проверка закона сохранения энергии
            if p_out > p_in:
                p_out = p_in * self.efficiency
                
            in_powers.append(p_in)
            outputs.append(p_out)
            
        return np.array(in_powers), np.array(outputs)

# Инициализация параметров
triangles_count = 1024
frequency_hz = 915e3
b_field_sweep = np.linspace(1e-6, 1e-4, 8)

harvester = MagnetoTopologicalHarvester(triangles_count, frequency_hz)
p_in_arr, p_out_arr = harvester.simulate_sweep(b_field_sweep)

# Вывод таблицы результатов (не менее 6 строк)
print("=== MTEH MULTIVERSE ARBITRAGE SWEEP TABLE ===")
print(f"{'B_Field (T)':<15} | {'P_In (W)':<15} | {'P_Out (W)':<15} | {'Efficiency':<10}")
print("-" * 63)
for b, pin, pout in zip(b_field_sweep, p_in_arr, p_out_arr):
    eff = (pout / pin) if pin > 0 else 0.0
    print(f"{b:<15.2e} | {pin:<15.6e} | {pout:<15.6e} | {eff:<10.4f}")