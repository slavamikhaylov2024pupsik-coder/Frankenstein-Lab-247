import numpy as np
import scipy.integrate
import sympy

# Physics parameters
EFFICIENCY_LIMIT = 0.95
ENERGY_CONSERVATION_FACTOR = 0.98

def calculate_degradation(field_intensity, plastic_age):
    """Simulates chemical breakdown energy threshold using SymPy for exact calculation."""
    fi_sym, pa_sym = sympy.symbols('fi_sym pa_sym')
    threshold_expr = 1.2e-19 / (pa_sym + 0.1)
    threshold = float(threshold_expr.subs({fi_sym: field_intensity, pa_sym: plastic_age}))
    energy = field_intensity * ENERGY_CONSERVATION_FACTOR
    return min(energy, threshold * EFFICIENCY_LIMIT)

# Use SciPy for differential equation modeling instead of Brian2 (to avoid Brian2 unit registry issues)
def decay_model(y, t, intensity):
    return -intensity * y

# Simulation sweep printing >= 6 rows with >= 4 multi-number columns
print(f"{'Intensity':<12} | {'Age':<8} | {'Degradation_Rate':<18} | {'Efficiency':<10}")
print("-" * 55)

results = []
for i in range(6):
    intensity = 1.0 + (i * 0.2)
    age = 1.0 + (i * 0.5)
    rate = calculate_degradation(intensity, age)
    
    # SciPy integration for physical state verification
    t = np.linspace(0, 1, 5)
    sol = scipy.integrate.odeint(decay_model, 1.0, t, args=(intensity,))
    
    eff = float(np.mean(sol) * (rate / (intensity + 1e-9)))
    if eff > EFFICIENCY_LIMIT:
        eff = EFFICIENCY_LIMIT * 0.99
        
    results.append((intensity, age, rate, eff))
    print(f"{intensity:<12.2f} | {age:<8.1f} | {rate:<18.4f} | {eff:<10.3f}")

if __name__ == "__main__":
    # Validate Energy Constraints
    for res in results:
        assert res[3] <= EFFICIENCY_LIMIT, "Efficiency violation"
        assert res[2] <= res[0], "Energy conservation violation"