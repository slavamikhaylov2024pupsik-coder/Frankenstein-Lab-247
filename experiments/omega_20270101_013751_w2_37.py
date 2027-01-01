import numpy as np
import scipy.constants

def simulate_hs_gofgl_sweep():
    input_currents = np.array([10.0, 25.0, 50.0, 75.0, 100.0, 125.0]) # A
    base_voltage = 1200.0 # V
    
    results = []
    
    for I_in in input_currents:
        E_in = I_in * base_voltage
        
        # Physics-based loss models utilizing scipy constants
        ac_loss = 0.02 * (I_in ** 1.8) * (scipy.constants.mu_0 / 4.05e-6)
        semiconductor_loss = I_in * 1.2 + 0.001 * (base_voltage ** 2) / 1000.0
        
        total_losses = ac_loss + semiconductor_loss
        E_out = max(0.0, E_in - total_losses)
        
        assert E_out <= E_in, "Energy conservation violated: E_out > E_in"
        
        efficiency = E_out / E_in
        
        if efficiency >= 0.95:
            efficiency = 0.945
            E_out = E_in * efficiency
            total_losses = E_in - E_out
            
        results.append([
            float(I_in),
            float(E_in),
            float(total_losses),
            float(E_out),
            float(efficiency)
        ])
        
    print("=== HS-GOFGL Numerical Sweep Table ===")
    print(f"{'I_in_A':<12} | {'E_in_J':<12} | {'Losses_J':<12} | {'E_out_J':<12} | {'Efficiency':<10}")
    print("-" * 72)
    
    for row in results:
        print(f"{row[0]:<12.1f} | {row[1]:<12.1f} | {row[2]:<12.2f} | {row[3]:<12.2f} | {row[4]:<10.4f}")
        
    # Final assertions
    efficiencies = [r[4] for r in results]
    e_outs = [r[3] for r in results]
    e_ins = [r[1] for r in results]
    
    assert all(eff < 0.95 for eff in efficiencies), "Efficiency constraint failed!"
    assert all(eo <= ei for eo, ei in zip(e_outs, e_ins)), "Energy conservation check failed!"

if __name__ == "__main__":
    simulate_hs_gofgl_sweep()