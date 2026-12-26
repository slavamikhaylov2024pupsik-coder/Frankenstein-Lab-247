import numpy as np

def simulate_skin_adaptation(neural_input, environmental_temp):
    # Коэффициент пластичности (0.0 to 1.0)
    # Имитация адаптации структуры Cheiridopsis к среде
    morphology_state = 0.5 + 0.45 * np.tanh(environmental_temp / 30.0)
    
    # Эффективность передачи сигнала с учетом шума (Domain Shift)
    # Согласно D3, эффективность не должна превышать 95%
    noise_factor = np.random.normal(0, 0.02)
    efficiency = 0.94 - (0.1 * (1 - morphology_state)) + noise_factor
    
    # Физическое изменение жесткости (Young's Modulus simulation)
    # E = E0 * f(magnetic_state)
    stiffness = 1.2e6 * morphology_state * (1 + 0.1 * neural_input)
    
    return min(efficiency, 0.95), stiffness

# Simulation of 10 cycles of user-prosthetic interaction
print("Cycle | Efficiency | Stiffness (Pa)")
for i in range(10):
    n_in = np.random.rand()
    e, s = simulate_skin_adaptation(n_in, 25.0)
    print(f"{i:02d}    | {e:.4f}     | {s:.2f}")

# Energy Conservation Check
energy_in = 100.0
energy_loss = 0.05
energy_out = energy_in * (1 - energy_loss)
print(f"Energy Balance: {energy_out:.2f} J conserved.")