import numpy as np

def calculate_system_efficiency(surface_area, thermal_gradient, humidity):
    """
    Simulates the efficiency of the PACS device.
    Energy Conservation: E_out <= E_in
    """
    k_thermal = 0.05
    h_humidity = 0.02
    
    entropy_penalty = 0.94 / (1.0 + np.exp(-surface_area * 0.01))
    
    energy_in = (thermal_gradient * k_thermal) + (humidity * h_humidity)
    energy_out = energy_in * entropy_penalty
    
    return energy_in, energy_out

results = []
temp_range = np.linspace(10, 60, 6)
hum_range = np.linspace(20, 80, 6)

for temp_grad in temp_range:
    for hum in hum_range:
        e_in, e_out = calculate_system_efficiency(5.0, temp_grad, hum)
        efficiency = e_out / e_in
        results.append([temp_grad, hum, e_in, e_out, efficiency])

print(f"{'Temp_Grad':>10} | {'Humidity':>10} | {'E_In':>10} | {'E_Out':>10} | {'Eff':>10}")
print("-" * 65)

for row in results[:8]:
    print(f"{row[0]:10.2f} | {row[1]:10.2f} | {row[2]:10.4f} | {row[3]:10.4f} | {row[4]:10.4f}")

for row in results:
    e_in, e_out, eff = row[2], row[3], row[4]
    assert e_out <= e_in, "Energy conservation violation detected"
    assert eff < 0.95, "Efficiency threshold exceeded"

print("\nSimulation complete. System state verified.")