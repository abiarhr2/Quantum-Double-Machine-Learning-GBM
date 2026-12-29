"""QNN template and controlled circuit variants."""
from dataclasses import dataclass, asdict

import numpy as np


@dataclass(frozen=True)
class Config:
    lr: float = .05
    layers: int = 3
    std: float = .1
    model: str = "pca"
    reupload: bool = False
    layerwise: bool = False

    @property
    def qubits(self):
        return 12 if self.model == "qnn12" else 4

    def as_dict(self):
        return asdict(self)


def initialize(config, seed):
    return config.std * np.random.RandomState(seed).randn(config.layers, config.qubits, 3)


def circuit(config, active_layers, device="lightning.qubit"):
    import pennylane as qml

    wires = tuple(range(config.qubits))
    dev = qml.device(device, wires=wires)

    @qml.qnode(dev, diff_method="adjoint")
    def node(weights, x):
        qml.AngleEmbedding(x, wires=wires, rotation="Y")
        if config.reupload:
            for layer in range(active_layers):
                if layer:
                    qml.AngleEmbedding(x, wires=wires, rotation="Y")
                qml.StronglyEntanglingLayers(weights[layer:layer + 1], wires=wires,
                                            ranges=((layer % (len(wires) - 1)) + 1,))
        else:
            qml.StronglyEntanglingLayers(weights[:active_layers], wires=wires)
        return qml.expval(qml.PauliZ(0))

    return node


def resources(config, node, weights, n_features):
    import pennylane as qml

    tape = qml.workflow.construct_tape(node)(weights, np.zeros(n_features))
    counts = {}
    wire_depth = {}
    for template in tape.operations:
        for op in template.decomposition():
            counts[op.name] = counts.get(op.name, 0) + 1
            depth = 1 + max((wire_depth.get(w, 0) for w in op.wires), default=0)
            for w in op.wires:
                wire_depth[w] = depth
    return dict(parameters=config.layers * config.qubits * 3,
                gates=counts, depth=max(wire_depth.values(), default=0))
