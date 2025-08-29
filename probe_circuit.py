from qiskit import QuantumCircuit
import numpy as np

def apply_probe(psi_circuit, probe_params, subsystem_qubits, probe_config=None):
    """
    probe_config: dict, optional, e.g.
        {
            'entangling': 'cx', # or 'cz', 'cry', 'crz', etc.
            'nonlocal_gates': [('cz', 0, 3), ('swap', 0, 3)],
            'custom_gates': [('ry', 0, 1.23), ('crz', 1, 2, 0.5)]
        }
    """
    n = len(subsystem_qubits)
    probe = QuantumCircuit(n)
    param_map = []
    # Validate probe_config
    if probe_config:
        if 'nonlocal_gates' in probe_config:
            for gate in probe_config['nonlocal_gates']:
                if gate[1] >= n or gate[2] >= n:
                    raise ValueError(f"Invalid qubit index in nonlocal_gates: {gate}")
        if 'custom_gates' in probe_config:
            for gate in probe_config['custom_gates']:
                if gate[0] in ['ry', 'rz'] and gate[1] >= n:
                    raise ValueError(f"Invalid qubit index in custom_gates: {gate}")
                if gate[0] in ['crz', 'cry'] and (gate[1] >= n or gate[2] >= n):
                    raise ValueError(f"Invalid qubit index in custom_gates: {gate}")
    # Local RY rotations
    for i, q in enumerate(subsystem_qubits):
        probe.ry(probe_params[i], i)
        param_map.append({'param': probe_params[i], 'gate': 'ry', 'qubit': i})
    # Entangling gates (default: CNOT chain)
    entangling = 'cx'
    if probe_config and 'entangling' in probe_config:
        entangling = probe_config['entangling']
    for i in range(n-1):
        if entangling == 'cx':
            probe.cx(i, i+1)
            param_map.append({'gate': 'cx', 'qubits': (i, i+1)})
        elif entangling == 'cz':
            probe.cz(i, i+1)
            param_map.append({'gate': 'cz', 'qubits': (i, i+1)})
        elif entangling == 'cry' and len(probe_params) > n:
            probe.cry(probe_params[n+i], i, i+1)
            param_map.append({'param': probe_params[n+i], 'gate': 'cry', 'qubits': (i, i+1)})
        elif entangling == 'crz' and len(probe_params) > n:
            probe.crz(probe_params[n+i], i, i+1)
            param_map.append({'param': probe_params[n+i], 'gate': 'crz', 'qubits': (i, i+1)})
    # Non-local gates
    if probe_config and 'nonlocal_gates' in probe_config:
        for gate in probe_config['nonlocal_gates']:
            if gate[0] == 'cz':
                probe.cz(gate[1], gate[2])
                param_map.append({'gate': 'cz', 'qubits': (gate[1], gate[2])})
            elif gate[0] == 'swap':
                probe.swap(gate[1], gate[2])
                param_map.append({'gate': 'swap', 'qubits': (gate[1], gate[2])})
    else:
        if n > 2:
            probe.cz(0, n-1)
            probe.swap(0, n-1)
            param_map.append({'gate': 'cz', 'qubits': (0, n-1)})
            param_map.append({'gate': 'swap', 'qubits': (0, n-1)})
    # Custom gates
    if probe_config and 'custom_gates' in probe_config:
        for gate in probe_config['custom_gates']:
            if gate[0] == 'ry':
                probe.ry(gate[2], gate[1])
                param_map.append({'param': gate[2], 'gate': 'ry', 'qubit': gate[1]})
            elif gate[0] == 'rz':
                probe.rz(gate[2], gate[1])
                param_map.append({'param': gate[2], 'gate': 'rz', 'qubit': gate[1]})
            elif gate[0] == 'crz':
                probe.crz(gate[3], gate[1], gate[2])
                param_map.append({'param': gate[3], 'gate': 'crz', 'qubits': (gate[1], gate[2])})
            elif gate[0] == 'cry':
                probe.cry(gate[3], gate[1], gate[2])
                param_map.append({'param': gate[3], 'gate': 'cry', 'qubits': (gate[1], gate[2])})
    # Combine probe with psi_circuit
    full_circuit = psi_circuit.copy()
    full_circuit.compose(probe, qubits=subsystem_qubits, inplace=True)
    # Witness analysis: summary, gate sequence, param map, depth, connectivity
    summary = probe.count_ops()
    gate_sequence = [(g[0].name, g[1]) for g in probe.data]
    depth = probe.depth()
    connectivity = probe.num_connected_components() if hasattr(probe, 'num_connected_components') else None
    witness = {
        'summary': summary,
        'gate_sequence': gate_sequence,
        'param_map': param_map,
        'depth': depth,
        'connectivity': connectivity
    }
    return full_circuit, probe, witness
