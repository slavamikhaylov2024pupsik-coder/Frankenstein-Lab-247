import numpy as np
from scipy.integrate import odeint

def calculate_chiral_energy_transfer(tau_array, input_energy):
    absorption_efficiency = 1.0 - np.exp(-input_energy / (1.0 + tau_array))
    net_efficiency = absorption_efficiency * 0.92
    return net_efficiency

tau_vals = np.array([0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5])
energy_input = np.array([5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0])
efficiencies = calculate_chiral_energy_transfer(tau_vals, energy_input)

print("=== ТАБЛИЦА ВАЛИДАЦИИ ФИЗИЧЕСКИХ ПАРАМЕТРОВ ===")
print(f"{'Relaxation_Tau_ms':<20} | {'Input_Energy_J':<15} | {'Transfer_Efficiency':<20}")
print("-" * 63)
for t, e, eff in zip(tau_vals, energy_input, efficiencies):
    print(f"{t:<20} | {e:<15} | {eff:<20.4f}")
print("-" * 63)

def lif_neuron_model():
    def model(v, t, I):
        taum = 10.0
        el = -70.0
        resist = 500.0
        return (el - v + resist * I) / taum

    t = np.linspace(0, 100, 1000)
    v0 = -70.0
    I_val = 1.2
    v_solution = odeint(model, v0, t, args=(I_val,))
    spikes = np.sum(np.diff(v_solution.flatten() > -50.0) > 0)
    return spikes

spikes_count = lif_neuron_model()
print(f"Симуляция нейро-интерфейса завершена. Зарегистрировано спайков: {spikes_count}")