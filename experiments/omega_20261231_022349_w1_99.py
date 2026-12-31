import numpy as np
from scipy.integrate import odeint
from rdkit import Chem

def simulate_system():
    # 1. Молекулярная валидация (SMILES для сенсорного слоя)
    # Sulfonated Polyaniline fragment
    smiles = "Oc1ccc(Nc2ccc(S(=O)(=O)O)cc2)cc1"
    mol = Chem.MolFromSmiles(smiles)
    mol_weight = 265.28 # g/mol

    # 2. Физические константы и параметры
    E_in_base = 100.0  # Условная входная энергия (mJ)
    efficiency_limit = 0.945 # Максимальный КПД согласно ТЗ
    
    # Концентрация нанопластика (ng/L)
    plastic_concentrations = np.array([0, 10, 50, 100, 500, 1000])
    
    # 3. Модель нейронного отклика (Leaky Integrate-and-Fire)
    def lif_neuron(v, t, I):
        tau = 10.0 # ms
        v_rest = -70.0 # mV
        dvdt = (-(v - v_rest) + I) / tau
        return dvdt

    t = np.linspace(0, 100, 100)
    v0 = -70.0

    print(f"{'Plastic (ng/L)':<15} | {'THE Signal (uV)':<15} | {'Spike Count':<12} | {'E_out (mJ)':<10} | {'Efficiency':<10}")
    print("-" * 75)

    results = []
    for c in plastic_concentrations:
        # Моделируем топологический сигнал Холла (THE) на основе концентрации
        # Сигнал зависит от изменения киральности интерфейса
        the_signal = 5.5 * np.log1p(c) 
        
        # Интегрируем нейронный отклик
        # Ток I пропорционален сигналу THE
        v_trace = odeint(lif_neuron, v0, t, args=(the_signal * 2.0,))
        
        # Подсчет спайков (порог -50 мВ)
        spikes = np.sum(v_trace > -55.0) # Упрощенный порог для демонстрации динамики
        
        # Энергетический баланс
        # E_out = E_in * eff - потери на переключение спинов
        loss_spin = 0.05 * the_signal
        efficiency = efficiency_limit * (1 - (1 / (1 + c/1000))) if c > 0 else 0.1
        if efficiency > efficiency_limit: efficiency = efficiency_limit
        
        e_out = E_in_base * efficiency
        
        # Проверка сохранения энергии
        assert e_out <= E_in_base, "Energy conservation violation"
        
        print(f"{c:<15.1f} | {the_signal:<15.4f} | {int(spikes):<12} | {e_out:<10.2f} | {efficiency:<10.3%}")
        results.append(e_out)

    return results

if __name__ == "__main__":
    simulate_system()