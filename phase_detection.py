from scipy.optimize import minimize
import numpy as np
import matplotlib.pyplot as plt
import csv
from state_preparation import prepare_state
from probe_circuit import apply_probe
from cost_function import compute_cost
from experiments import get_tfim_hamiltonian

def sweep_tfim_phase(n, h_vals):
    results = []
    for h in h_vals:
        ham = get_tfim_hamiltonian(n, h)
        psi_circuit = prepare_state(n_qubits=n, H=ham)
        subsystem_qubits = list(range(n))
        def cost_fn(params):
            full_circuit, probe, witness = apply_probe(psi_circuit, params, subsystem_qubits)
            return compute_cost(full_circuit, ham, subsystem_qubits)
        init_params = np.random.uniform(0, np.pi, n+2)
        result = minimize(cost_fn, init_params, method='COBYLA')
        best_params = result.x
        best_cost = result.fun
        print(f"DEBUG: h={h}, best_cost={best_cost}, best_params={best_params}")
        # Try a few random probe params for comparison
        for _ in range(3):
            rand_params = np.random.uniform(0, np.pi, n+2)
            rand_cost = cost_fn(rand_params)
            print(f"DEBUG: h={h}, rand_cost={rand_cost}, rand_params={rand_params}")
        full_circuit, probe, witness = apply_probe(psi_circuit, best_params, subsystem_qubits)
        results.append({'h': h, 'cost': best_cost, 'witness': witness})
    return results

def detect_phase_transition(results):
    costs = [r['cost'] for r in results]
    h_vals = [r['h'] for r in results]
    diffs = np.diff(costs)
    transition_indices = np.where(np.abs(diffs) > np.std(diffs)*2)[0]
    return h_vals, costs, transition_indices

def plot_phase_detection(h_vals, costs, transition_indices):
    plt.plot(h_vals, costs, marker='o')
    for idx in transition_indices:
        plt.axvline(h_vals[idx], color='r', linestyle='--', label='Detected transition')
    plt.xlabel('Transverse field h')
    plt.ylabel('Cost function')
    plt.title('Phase transition detection in TFIM')
    plt.legend()
    plt.savefig('fig_phase_detection.png')
    plt.close()

def main():
    n = 3
    h_vals = np.linspace(0.1, 2.0, 20)
    print("Starting phase sweep...")
    results = sweep_tfim_phase(n, h_vals)
    print("Sweep complete. Detecting transitions...")
    h_vals, costs, transition_indices = detect_phase_transition(results)
    plot_phase_detection(h_vals, costs, transition_indices)
    print(f"Detected possible phase transitions at h = {[h_vals[i] for i in transition_indices]}")

    # Export data to CSV
    with open('tfim_phase_sweep.csv', 'w', newline='') as csvfile:
        fieldnames = ['h', 'cost', 'depth', 'gate_count', 'connectivity']
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        for r in results:
            writer.writerow({
                'h': float(r['h']),
                'cost': float(r['cost']),
                'depth': r['witness']['depth'],
                'gate_count': sum(r['witness']['summary'].values()),
                'connectivity': r['witness']['connectivity']
            })
    print('Sweep data exported to tfim_phase_sweep.csv')

if __name__ == '__main__':
    main()
