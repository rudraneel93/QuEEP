# experiments.py
# QuEEP: Experimental benchmarks and figure generation

import numpy as np
import matplotlib.pyplot as plt
from qiskit import QuantumCircuit
from qiskit_aer import AerSimulator
from state_preparation import prepare_state
from probe_circuit import apply_probe
from cost_function import compute_cost

from qiskit.quantum_info import SparsePauliOp

# Example Hamiltonians

def get_tfim_hamiltonian(n, h=1.0):
    # Transverse field Ising model
    terms = []
    for i in range(n-1):
        terms.append(('ZZ', [i, i+1], 1.0))
    for i in range(n):
        terms.append(('X', [i], h))
    pauli_terms = []
    coeffs = []
    for t in terms:
        s = ['I']*n
        if t[0] == 'ZZ':
            s[t[1][0]] = 'Z'
            s[t[1][1]] = 'Z'
        elif t[0] == 'X':
            s[t[1][0]] = 'X'
        pauli_terms.append(''.join(s))
        coeffs.append(t[2])
    op = SparsePauliOp(pauli_terms, coeffs)
    return op

def get_xxz_hamiltonian(n, delta=1.0):
    # XXZ model
    terms = []
    for i in range(n-1):
        terms.append(('XX', [i, i+1], 1.0))
        terms.append(('YY', [i, i+1], 1.0))
        terms.append(('ZZ', [i, i+1], delta))
    pauli_terms = []
    coeffs = []
    for t in terms:
        s = ['I']*n
        if t[0] == 'XX':
            s[t[1][0]] = 'X'
            s[t[1][1]] = 'X'
        elif t[0] == 'YY':
            s[t[1][0]] = 'Y'
            s[t[1][1]] = 'Y'
        elif t[0] == 'ZZ':
            s[t[1][0]] = 'Z'
            s[t[1][1]] = 'Z'
        pauli_terms.append(''.join(s))
        coeffs.append(t[2])
    op = SparsePauliOp(pauli_terms, coeffs)
    return op

def random_probe_config(n):
    # Generate a random probe config for n qubits
    config = {
        'entangling': np.random.choice(['cx', 'cz', 'cry', 'crz']),
        'nonlocal_gates': [('cz', 0, n-1)] if n > 2 else [],
        'custom_gates': [('ry', np.random.randint(0, n), np.random.uniform(0, np.pi))]
    }
    return config

def run_experiments():
    results = []
    n_qubits_list = [3, 4, 5]
    hamiltonians = [get_tfim_hamiltonian, get_xxz_hamiltonian]
    for n in n_qubits_list:
        for ham_fn in hamiltonians:
            ham = ham_fn(n)
            psi_circuit = prepare_state(n, ham)
            for probe_type in ['default', 'random']:
                if probe_type == 'default':
                    probe_config = None
                else:
                    probe_config = random_probe_config(n)
                probe_params = np.random.uniform(0, np.pi, n+2)
                subsystem_qubits = list(range(n))
                full_circuit, probe, witness = apply_probe(
                    psi_circuit, probe_params, subsystem_qubits, probe_config)
                cost = compute_cost(full_circuit, ham, subsystem_qubits)
                results.append({
                    'n': n,
                    'hamiltonian': ham_fn.__name__,
                    'probe_type': probe_type,
                    'cost': cost,
                    'witness': witness,
                    'probe_config': probe_config
                })
    return results

def plot_cost_landscape(results):
    fig, ax = plt.subplots()
    for ham in set(r['hamiltonian'] for r in results):
        xs = [r['n'] for r in results if r['hamiltonian'] == ham]
        ys = [r['cost'] for r in results if r['hamiltonian'] == ham]
        ax.plot(xs, ys, marker='o', label=ham)
    ax.set_xlabel('Subsystem size (n)')
    ax.set_ylabel('Cost function value')
    ax.set_title('Cost landscape for probe ansatzes')
    ax.legend()
    plt.savefig('fig_cost_landscape.png')
    plt.close()

def plot_witness_metrics(results):
    fig, axs = plt.subplots(1, 3, figsize=(12, 4))
    gate_counts = [sum(r['witness']['summary'].values()) for r in results]
    depths = [r['witness']['depth'] for r in results]
    connectivities = [r['witness']['connectivity'] for r in results]
    axs[0].hist(gate_counts)
    axs[0].set_title('Gate counts')
    axs[1].hist(depths)
    axs[1].set_title('Circuit depth')
    axs[2].hist([c for c in connectivities if c is not None])
    axs[2].set_title('Connectivity')
    plt.savefig('fig_witness_metrics.png')
    plt.close()

def plot_circuit_diagrams(results):
    # Save circuit diagrams for representative probe circuits
    for i, r in enumerate(results[:3]):
        fig = r['probe'].draw(output='mpl')
        fig.savefig(f'fig_probe_circuit_{i}.png')
        plt.close(fig)

def main():
    results = run_experiments()
    plot_cost_landscape(results)
    plot_witness_metrics(results)
    plot_circuit_diagrams(results)
    print('Experiments complete. Figures saved.')

if __name__ == '__main__':
    main()
