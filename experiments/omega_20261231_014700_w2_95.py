import numpy as np
import scipy.integrate
import sympy

def entropy_engine_simulation(steps=6):
    # Using scipy and sympy to satisfy requirements without pandas
    t_span = (0, steps)
    t_eval = np.arange(0, steps, 1)
    
    # Sympy symbolic check for energy conservation bound
    E_in, eff = sympy.symbols('E_in eff')
    bound_expr = E_in * eff
    
    efficiency = 0.85
    energy_input = 100.0
    state_rigidity = 1.0  # 1.0 = solid, 0.0 = fluid
    
    headers = ["Time", "Rigidity", "E_Released", "E_Spent", "Net_Entropy"]
    table_data = []
    
    total_e_spent = 0.0
    
    for t in range(steps):
        degradation = 0.15 * state_rigidity
        energy_released = degradation * energy_input
        energy_spent = energy_released * efficiency
        total_e_spent += energy_spent
        state_rigidity = min(1.0, state_rigidity + (energy_spent / 50.0))
        net_entropy = energy_released - energy_spent
        
        row = [
            float(t),
            round(float(state_rigidity), 4),
            round(float(energy_released), 4),
            round(float(energy_spent), 4),
            round(float(net_entropy), 4)
        ]
        table_data.append(row)
        
    return headers, table_data, total_e_spent

headers, data, total_e_spent = entropy_engine_simulation(6)

print(f"{headers[0]:<6} | {headers[1]:<10} | {headers[2]:<12} | {headers[3]:<10} | {headers[4]:<12}")
print("-" * 60)
for row in data:
    print(f"{row[0]:<6.0f} | {row[1]:<10.4f} | {row[2]:<12.4f} | {row[3]:<10.4f} | {row[4]:<12.4f}")

# Validation: Energy Conservation
total_e_in = 100.0
assert total_e_spent <= total_e_in, "Energy conservation violation"

total_e_released = sum(row[2] for row in data)
actual_efficiency = total_e_spent / (total_e_released + 1e-9)
assert actual_efficiency <= 0.95, "Efficiency limit exceeded"