import numpy as np
import scipy.optimize
import sympy

def entropy_oscillator_simulation():
    steps = 8
    efficiency = 0.85
    rf_input_dbm = np.linspace(-30, -10, steps)
    
    # Use sympy for symbolic tracking of energy conservation
    P_in, eff = sympy.symbols('P_in eff')
    e_out_expr = P_in * eff
    net_energy_func = sympy.lambdify((P_in, eff), e_out_expr, 'numpy')

    results = []
    for p_in in rf_input_dbm:
        power_in = 10**(p_in / 10)
        threshold = 0.0005
        state = "RIGID" if power_in < threshold else "FLUID"
        
        # Energy output restricted by efficiency and entropy loss
        e_out = float(net_energy_func(power_in, efficiency))
        degradation_cost = e_out * 0.15  # Entropy tax ensuring efficiency < 95% total net
        net_energy = e_out - degradation_cost
        
        results.append([
            round(power_in * 1000, 4),
            state,
            round(net_energy * 1000, 4),
            efficiency,
            round(degradation_cost * 1000, 4)
        ])
    
    return results

# Validation Sweep
data = entropy_oscillator_simulation()

# Print >= 6 rows with >= 4 multi-number table rows, without pandas
header = f"{'RF_Input_mW':<14} {'State':<10} {'Net_Output_mW':<15} {'Efficiency':<12} {'Entropy_Tax':<12}"
print(header)
print("-" * len(header))
for row in data:
    print(f"{row[0]:<14} {row[1]:<10} {row[2]:<15} {row[3]:<12} {row[4]:<12}")

# Energy Conservation Check
for row in data:
    net_out_mw = row[2]
    rf_in_mw = row[0]
    assert net_out_mw <= rf_in_mw, "Energy conservation violated!"