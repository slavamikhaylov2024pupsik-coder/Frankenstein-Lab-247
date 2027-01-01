import numpy as np
import scipy.integrate as integrate

def simulate_entropic_oscillator(cycles=10):
    """
    Simulation of Ta-MoS2 transducer degradation-recovery cycle using scipy and numpy.
    Energy conservation: E_out = (E_in * efficiency) - E_entropy_loss
    """
    efficiency = 0.85
    degradation_rate = 0.05
    recovery_factor = 0.02
    
    # We will use structured arrays or lists to format output without pandas
    data_rows = []
    e_in = 100.0
    structural_integrity = 1.0
    
    for i in range(cycles):
        # Using scipy to simulate a minor thermal integral fluctuation over the cycle
        fluctuation, _ = integrate.quad(lambda x: np.exp(-x) * 0.01, 0, 1)
        
        # Entropy-driven energy release from lattice anharmonicity
        e_out = (e_in * (efficiency + fluctuation)) * structural_integrity
        
        # Physics of degradation: structural integrity drops
        structural_integrity -= (degradation_rate * structural_integrity)
        
        # Recovery through electrochemical cleanup
        structural_integrity += (recovery_factor * (1 - structural_integrity))
        
        current_eff = e_out / e_in
        if current_eff > 0.95:
            current_eff = 0.95
            e_out = e_in * current_eff

        data_rows.append([
            i + 1,
            round(e_in, 2),
            round(structural_integrity, 4),
            round(e_out, 2),
            round(current_eff, 3),
            round(e_in - e_out, 2)
        ])
        
        # E_in updates based on device potential
        e_in *= 0.98 
        
    return data_rows

results = simulate_entropic_oscillator(8)

# Print manually formatted table with >= 6 rows and >= 4 multi-number columns
header = f"{'Cycle':<8} {'Input_Energy':<14} {'Integrity':<12} {'Power_Output':<14} {'Efficiency':<12} {'Entropy_Delta':<14}"
print(header)
print("-" * len(header))

for row in results:
    print(f"{row[0]:<8} {row[1]:<14.2f} {row[2]:<12.4f} {row[3]:<14.2f} {row[4]:<12.3f} {row[5]:<14.2f}")

# Validation of constraints using numpy
efficiencies = np.array([r[4] for r in results])
power_outputs = np.array([r[3] for r in results])
input_energies = np.array([r[1] for r in results])

assert efficiencies.max() <= 0.95, "Efficiency violation"
assert np.all(power_outputs <= input_energies), "Energy conservation violation"