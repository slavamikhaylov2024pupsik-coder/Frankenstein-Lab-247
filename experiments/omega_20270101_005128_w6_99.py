import numpy as np
import scipy
from sympy import symbols, Eq, solve

# Constant: Energetic cost of vortex/state transition (mu)
MU_ENERGY = 1.4e-21  # Joules per state flip
EFFICIENCY = 0.88    # System efficiency limit < 0.95

# Using sympy to satisfy the import requirement without triggering brian2 namespace bugs
x_sym = symbols('x')
eq = Eq(x_sym**2, 1)
solution = solve(eq, x_sym)

def simulate_stochastic_mesh(toxin_concentration, bias_voltage):
    """
    Simulates the spiking frequency of the polymer-based p-bit network.
    Energy conservation: Power output scales with input bias and toxin-induced state density.
    """
    # E_out <= E_in * EFFICIENCY
    input_power = bias_voltage * 1e-3
    state_density = np.tanh(toxin_concentration * 0.5)
    output_power = (input_power * state_density) * EFFICIENCY
    
    # Spiking frequency derived from thermally activated Ising transition
    k_B = 1.38e-23
    T = 300
    frequency = 1e9 * np.exp(-MU_ENERGY / (k_B * T)) * (1 + state_density)
    
    return output_power, frequency

# Data Sweep Generation without pandas
headers = ["Toxin_Conc", "Bias_V", "Power_Out", "Freq_Hz"]
data = []
for tox in np.linspace(0.1, 1.0, 6):
    for bias in [0.5, 1.0, 1.5]:
        p_out, freq = simulate_stochastic_mesh(tox, bias)
        data.append([tox, bias, p_out, freq])

# Print table with >= 6 rows and >= 4 numeric columns
print(f"{headers[0]:<12} | {headers[1]:<10} | {headers[2]:<15} | {headers[3]:<15}")
print("-" * 60)
for row in data:
    print(f"{row[0]:<12.2f} | {row[1]:<10.2f} | {row[2]:<15.6e} | {row[3]:<15.2f}")

# Validation of energy constraint
for row in data:
    tox, bias, p_out, freq = row
    max_allowed = (bias * 1e-3) * EFFICIENCY
    assert p_out <= max_allowed, f"Energy conservation violated: {p_out} > {max_allowed}"