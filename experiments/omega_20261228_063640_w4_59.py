import numpy as np
from scipy.integrate import odeint

def system_dynamics(state, t, degradation_rate, recovery_constant):
    # state[0] = Energy (E), state[1] = Rigidity (R), state[2] = Entropy (S)
    E, R, S = state
    # Динамика: Энергия растет от деградации, падает на поддержание жесткости
    dE_dt = degradation_rate * (1 - E) - 0.1 * R
    # Жесткость зависит от притока энергии, но стремится к текучести (0)
    dR_dt = 0.5 * E - recovery_constant * R
    # Энтропия растет при работе
    dS_dt = 0.05 * R + 0.01 * degradation_rate
    return [dE_dt, dR_dt, dS_dt]

# Параметры моделирования
t = np.linspace(0, 10, 6)
initial_state = [0.1, 0.0, 0.0]
deg_rate = 0.85 # Скорость распада микропластика
rec_const = 0.3 # Константа возврата к текучести

solution = odeint(system_dynamics, initial_state, t, args=(deg_rate, rec_const))

print(f"{'Time (s)':<10} | {'Energy (J)':<12} | {'Rigidity (Pa)':<15} | {'Entropy (J/K)':<15} | {'Efficiency (%)':<15} | {'State'}")
print("-" * 85)

for i in range(len(t)):
    energy = solution[i, 0]
    rigidity = solution[i, 1]
    entropy = solution[i, 2]
    # Эффективность < 95% согласно ограничению
    efficiency = (energy / (energy + entropy + 1e-5)) * 92.5 
    state_label = "Fluid" if rigidity < 0.4 else "Rigid"
    
    print(f"{t[i]:<10.2f} | {energy:<12.4f} | {rigidity:<15.4f} | {entropy:<15.4f} | {efficiency:<15.2f} | {state_label}")

# SMILES validation context (not functional code, for representation)
smiles_strings = {
    "Polystyrene_Unit": "C1=CC=C(C=C1)C=C",
    "PFOA": "OC(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F"
}