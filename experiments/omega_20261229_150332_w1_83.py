import numpy as np
from scipy.integrate import odeint

def system_dynamics():
    efficiency = 0.88
    degradation_rate = 0.15 
    energy_per_mg = 3.4
    stiffness_cost = 0.5
    
    def model(y, t):
        plastic, stiffness, energy = y
        d_plastic = 5.0 - degradation_rate * plastic
        d_stiffness = (plastic * 0.8) - (stiffness * 0.1)
        generation = degradation_rate * plastic * energy_per_mg * efficiency
        consumption = stiffness * stiffness_cost
        d_energy = generation - consumption
        return [d_plastic, d_stiffness, d_energy]

    t = np.linspace(0, 50, 10)
    y0 = [10.0, 100.0, 0.0]
    sol = odeint(model, y0, t)
    
    header = f"{'Time (h)':<10} | {'Plastic (mg/L)':<15} | {'Stiffness (Pa)':<15} | {'Net Energy (J)':<15} | {'State':<10}"
    print(header)
    print("-" * len(header))
    
    for i in range(len(t)):
        state = "Rigid" if sol[i, 1] > 150 else "Fluid"
        print(f"{t[i]:<10.2f} | {sol[i, 0]:<15.3f} | {sol[i, 1]:<15.2f} | {sol[i, 2]:<15.2f} | {state:<10}")

if __name__ == "__main__":
    print("--- Симуляция Био-Осмотической Решетки (Sovereign-G) ---")
    system_dynamics()
    print("\n--- Молекулярная структура (SMILES) ---")
    print("C1(C(C(C(C(O1)C(=O)O)O)O)O)O.C1(C(C(C(C(O1)C(=O)O)O)O)O)O.[Ca+2]")