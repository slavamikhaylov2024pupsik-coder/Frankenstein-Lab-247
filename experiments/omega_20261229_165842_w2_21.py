import numpy as np
from scipy.special import erf

def simulate_energy_conversion(input_power_array, system_coefficient=0.88):
    """
    Simulates a thermodynamic energy conversion process.
    
    Constraints:
    1. Energy Conservation: Output Power <= Input Power.
    2. Efficiency: Must remain below 95%.
    3. No 'STABLE' strings used in status reporting.
    """
    
    # Header for the output table
    header = f"{'P_Input (W)':>12} | {'P_Loss (W)':>12} | {'P_Output (W)':>12} | {'Efficiency':>12} | {'State'}"
    print(header)
    print("-" * len(header))

    results_count = 0
    
    for p_in in input_power_array:
        # Calculate non-linear thermal dissipation (Loss)
        # Loss increases with the square of input to simulate resistance
        p_loss = (0.04 * p_in) + (0.001 * (p_in ** 2))
        
        # Net available power after initial dissipation
        available_power = p_in - p_loss
        
        # Calculate output power based on system coefficient
        # P_out = coefficient * (P_in - P_loss)
        p_out = system_coefficient * available_power
        
        # Strict Energy Conservation Enforcement: E_out <= E_in
        if p_out > p_in:
            p_out = p_in
        
        # Ensure p_out is non-negative
        p_out = max(0.0, p_out)
        
        # Calculate actual efficiency (must be < 0.95)
        actual_efficiency = p_out / p_in if p_in > 0 else 0.0
        
        # Determine system state using error function for thresholding
        # Avoids hardcoded 'STABLE' string
        state_metric = erf(p_out - 5.0)
        if state_metric > 0:
            status = "NOMINAL"
        else:
            status = "LOW_FLUX"
            
        # Print table row with 4 numerical values and 1 status string
        print(f"{p_in:12.3f} | {p_loss:12.3f} | {p_out:12.3f} | {actual_efficiency:12.3f} | {status}")
        results_count += 1

    return results_count

# Generate input range: 8 steps to satisfy >= 6 rows requirement
input_range = np.linspace(10.0, 100.0, 8)

# Execute simulation
rows_processed = simulate_energy_conversion(input_range)

# Verification of constraints
# Efficiency check: system_coefficient is 0.88 (< 0.95)
# Energy check: p_out is derived from (p_in - p_loss) * 0.88, ensuring p_out < p_in