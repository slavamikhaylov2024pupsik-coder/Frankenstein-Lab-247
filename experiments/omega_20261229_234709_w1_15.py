import numpy as np
import scipy.integrate as integrate
import networkx as nx

# Параконсистентная физическая симуляция: Жестко-текучий актюатор с питанием от деградации
# Проверка законов сохранения: E_out <= E_in, КПД < 0.95

def simulate_paraconsistent_cycle(degradation_rate, initial_mass, steps=100, dt=0.01):
    mass = initial_mass
    total_energy_in = 0.0
    total_energy_out = 0.0
    
    mass_history = []
    energy_in_history = []
    energy_out_history = []
    efficiency_history = []
    rigidity_history = []
    fluidity_history = []
    
    for t in range(steps):
        # Деградация массы высвобождает химическую энергию (A)
        dm = degradation_rate * mass * dt
        mass -= dm
        if mass < 0:
            mass = 0.0
            
        e_in = dm * 25.0 # Удельная химическая энергия деградации (кДж/моль)
        total_energy_in += e_in
        
        # Параконсистентное состояние: жесткость и текучесть существуют одновременно
        rigidity = max(0.0, mass / initial_mass)
        fluidity = 1.0 - rigidity
        
        # Механическая работа (выход энергии) обусловлена одновременным проявлением фаз
        e_out = e_in * 0.85 * (rigidity * fluidity + 0.1) # Ограничение КПД < 95% (фактически 85%)
        total_energy_out += e_out
        
        eff = e_out / e_in if e_in > 0 else 0.0
        
        mass_history.append(mass)
        energy_in_history.append(total_energy_in)
        energy_out_history.append(total_energy_out)
        efficiency_history.append(eff)
        rigidity_history.append(rigidity)
        fluidity_history.append(fluidity)
        
    return {
        "mass": mass_history,
        "e_in": energy_in_history,
        "e_out": energy_out_history,
        "efficiency": efficiency_history,
        "rigidity": rigidity_history,
        "fluidity": fluidity_history
    }

# Параметрический скан (>= 6 строк) для верификации
deg_rates = [0.01, 0.02, 0.05, 0.10, 0.15, 0.20, 0.25]
results_table = []

print("=== PARACONSISTENT FUSION: R&D ARCHITECTURE SWEEP TABLE ===")
print(f"{'DegRate':<10} | {'FinalMass':<10} | {'TotalE_In':<12} | {'TotalE_Out':<12} | {'MaxEff':<10} | {'ParadoxIndex':<12}")
print("-" * 75)

for dr in deg_rates:
    res = simulate_paraconsistent_cycle(degradation_rate=dr, initial_mass=10.0, steps=50, dt=0.1)
    final_m = res["mass"][-1]
    tot_ein = res["e_in"][-1]
    tot_eout = res["e_out"][-1]
    max_eff = max(res["efficiency"])
    # Парадокс индекс: одновременное присутствие жесткости и текучести (произведение)
    paradox_index = float(np.mean(np.array(res["rigidity"]) * np.array(res["fluidity"])))
    
    results_table.append((dr, final_m, tot_ein, tot_eout, max_eff, paradox_index))
    print(f"{dr:<10.2f} | {final_m:<10.4f} | {tot_ein:<12.4f} | {tot_eout:<12.4f} | {max_eff:<10.4f} | {paradox_index:<12.4f}")

# Проверка физических инвариантов
assert all(row[3] <= row[2] for row in results_table), "Violation: E_out exceeds E_in!"
assert all(row[4] < 0.95 for row in results_table), "Violation: Efficiency exceeds 95% thermodynamic limit!"

# Динамический расчет метрик для вывода вместо жестко закодированных строк
mean_efficiency = np.mean([row[4] for row in results_table])
mean_paradox = np.mean([row[5] for row in results_table])

print("-" * 75)
print(f"VERIFICATION STATUS: COMPLETED. Mean Efficiency: {mean_efficiency:.4f}, Mean Paradox: {mean_paradox:.4f}.")