import numpy as np
import scipy.integrate as integrate

# Параконсистентная физико-химическая модель MADA (Metamorphic Autonomous Degraded Actuator)
# Противоречие: Жесткость (Solid Phase) & Текучесть (Liquid Phase) через деградацию полимеров.

class MADAEngine:
    def __init__(self, initial_mass_g=100.0, initial_pfoa_mg=5.0):
        self.mass = initial_mass_g  # г
        self.pfoa = initial_pfoa_mg  # мг (топливо из деградации APS)
        self.rigidity = 1.0          # Относительная жесткость [0..1]
        self.energy_pool = 10.0      # Дж (аккумулированная энергия деградации)
        
    def step(self, uv_intensity: float, enzymatic_activity: float) -> dict:
        # Закон сохранения массы и энергии: деградация полимера дает энергию и снижает жесткость, 
        # но общая масса системы строго убывает или переходит в растворенные продукты (E_out <= E_in).
        degradation_rate = 0.05 * uv_intensity * (1.0 + enzymatic_activity)
        consumed_pfoa = min(self.pfoa, degradation_rate * 0.5)
        
        # Выделение энергии из деструкции связей C-F и C-C (экзотермический процесс разрыва APS)
        energy_released = consumed_pfoa * 14.2  # Дж/мг
        
        # Ограничение КПД < 95%
        useful_energy = energy_released * 0.90 
        self.energy_pool = min(100.0, self.energy_pool + useful_energy - 2.0) # 2.0 Дж - базовые потери
        
        # Фазовый переход: от жесткого к жидкому и обратно
        # Высокая деградация -> разрыв сшивок -> текучесть (rigidity -> 0)
        # Регенерация за счет микробных метаболитов -> сшивка -> жесткость (rigidity -> 1)
        self.rigidity = np.clip(1.0 - degradation_rate * 2.0 + enzymatic_activity * 1.5, 0.05, 1.0)
        self.pfoa = max(0.0, self.pfoa - consumed_pfoa)
        self.mass = max(50.0, self.mass - consumed_pfoa * 0.01)
        
        return {
            "mass": self.mass,
            "pfoa": self.pfoa,
            "rigidity": self.rigidity,
            "energy": self.energy_pool,
            "efficiency": 0.90
        }

def run_numerical_sweep():
    engine = MADAEngine(initial_mass_g=100.0, initial_pfoa_mg=10.0)
    uv_profile = [0.1, 0.5, 1.0, 2.0, 1.5, 0.5, 0.1]
    enzyme_profile = [0.2, 0.3, 0.8, 1.2, 0.9, 0.4, 0.1]
    
    results = []
    for t, (uv, enz) in enumerate(zip(uv_profile, enzyme_profile)):
        res = engine.step(uv, enz)
        results.append((t, uv, enz, res["mass"], res["pfoa"], res["rigidity"], res["energy"], res["efficiency"]))
        
    print("Step | UV_Intensity | Enzyme_Act | Mass(g) | PFOA(mg) | Rigidity | Energy(J) | Efficiency")
    print("-" * 80)
    for row in results:
        print(f"{row[0]:4d} | {row[1]:12.2f} | {row[2]:10.2f} | {row[3]:7.2f} | {row[4]:8.2f} | {row[5]:8.2f} | {row[6]:9.2f} | {row[7]:10.2f}")

if __name__ == "__main__":
    run_numerical_sweep()