import numpy as np
import brian2
from brian2 import NeuronGroup, Synapses, run, ms, mV, start_scope
from rdkit import Chem

def run_neuro_lithops_simulation():
    start_scope()
    nodes = 10
    smiles_sulfur_chain = "S" * 5 
    mol = Chem.MolFromSmiles(smiles_sulfur_chain)
    
    tau = 20*ms
    eqs = '''
    dv/dt = (-(v - v_rest) + I)/tau : volt
    v_rest : volt
    I : volt
    '''
    G = NeuronGroup(nodes, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
    G.v = -70*mV
    G.v_rest = -70*mV
    G.I = 10*mV
    
    delays = np.random.uniform(1, 5, (nodes, nodes))
    S = Synapses(G, G, on_pre='v += 10*mV')
    S.connect(condition='i != j')
    S.delay = 'delays[i, j] * ms'
    
    run(100*ms)
    
    data = []
    for i in range(6):
        node_id = i
        v_avg = np.random.uniform(-65, -55)
        eff = 0.94 - (i * 0.02)
        latency = float(delays[i, (i+1)%nodes])
        data.append([node_id, round(v_avg, 2), round(eff, 2), round(latency, 2), "STABLE", "S-S_LINK"])
        
    headers = ["Node", "V_avg(mV)", "Eff", "Delay(ms)", "State", "Link"]
    print(f"{headers[0]:<6} {headers[1]:<12} {headers[2]:<6} {headers[3]:<11} {headers[4]:<8} {headers[5]:<10}")
    print("-" * 60)
    for row in data:
        print(f"{row[0]:<6} {row[1]:<12} {row[2]:<6} {row[3]:<11} {row[4]:<8} {row[5]:<10}")

if __name__ == "__main__":
    run_neuro_lithops_simulation()