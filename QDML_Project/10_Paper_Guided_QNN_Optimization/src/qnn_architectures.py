"""Four-qubit controlled circuits with explicit connectivity and feature maps."""
from dataclasses import dataclass, asdict
import numpy as np

from .initialization import initialize as draw


@dataclass(frozen=True)
class Candidate:
    lr: float = .05
    layers: int = 3
    std: float = .1
    model: str = "pca"
    layerwise: bool = False
    initialization: str = "gaussian"
    init_mean: float = 0.
    beta_alpha: float = 2.
    beta_beta: float = 5.
    rotation: str = "rot"
    topology: str = "strong_default"
    encoding: str = "RY"
    optimizer: str = "adam"
    rhobeg: float = .1
    cobyla_tol: float = .0001
    spsa_a: float = .05
    spsa_c: float = .1
    max_objective_calls: int = 1200

    @property
    def qubits(self):
        return 4

    @property
    def angles(self):
        return {"rot": 3, "ry_rz": 2, "ry": 1}[self.rotation]

    def as_dict(self):
        values = asdict(self)
        if self.rotation == "rot":
            del values["rotation"]
        return values

    @classmethod
    def from_mapping(cls, values):
        values = dict(values)
        if values.pop("reupload", False) is not False:
            raise ValueError("Experiment 10 requires single data encoding")
        candidate = cls(**values)
        candidate.validate()
        return candidate

    def validate(self):
        if self.model != "pca" or self.layers not in (1, 2, 3, 4):
            raise ValueError("The provisional search keeps four PCA components and the audited depth range")
        if self.optimizer not in ("adam", "cobyla", "spsa", "qng"):
            raise ValueError("Unsupported optimizer")
        if self.optimizer != "adam" and self.layerwise:
            raise ValueError("Non-Adam layerwise combinations need a separately reviewed schedule")
        if self.topology not in ("strong_default", "linear_cnot", "ring", "pairwise", "full", "none") or self.encoding not in ("RY", "RX", "IQP", "IQP_NO_ZZ", "IQP_LINEAR_ZZ"):
            raise ValueError("Unknown circuit variant")
        if self.rotation not in ("rot", "ry_rz", "ry"):
            raise ValueError("Unknown circuit variant")
        if self.lr <= 0 or self.std <= 0 or self.max_objective_calls < 1:
            raise ValueError("Invalid candidate budget or scale")


def initial_weights(config, seed):
    return draw((config.layers, 4, config.angles), seed, config.initialization, config.init_mean,
                config.std, config.beta_alpha, config.beta_beta)


def connections(topology, layer):
    chain = ((0, 1), (1, 2), (2, 3))
    distance = 1 + layer % 3
    return {
        "strong_default": tuple((i, (i + distance) % 4) for i in range(4)),
        "linear_cnot": chain,
        "ring": chain + ((3, 0),),
        "pairwise": ((0, 1), (2, 3)) if layer % 2 == 0 else ((1, 2),),
        "full": tuple((i, j) for i in range(4) for j in range(i + 1, 4)),
        "none": (),
    }[topology]


def circuit(config, active_layers, device="lightning.qubit"):
    import pennylane as qml
    config.validate()
    wires = tuple(range(4))
    dev = qml.device(device, wires=wires)

    def encode(x):
        if config.encoding in ("RY", "RX"):
            qml.AngleEmbedding(x, wires=wires, rotation=config.encoding[-1])
        else:
            # IQP-inspired, one repetition. Input remains four-dimensional.
            z = x / np.pi
            for i in wires:
                qml.Hadamard(wires=i)
            for i in wires:
                qml.RZ(2 * z[i], wires=i)
            pairs = {
                "IQP": tuple((i, j) for i in wires for j in wires if i < j),
                "IQP_NO_ZZ": (),
                "IQP_LINEAR_ZZ": ((0, 1), (1, 2), (2, 3)),
            }
            for i, j in pairs[config.encoding]:
                qml.IsingZZ(2 * z[i] * z[j], wires=(i, j))

    @qml.qnode(dev, diff_method="adjoint")
    def node(weights, x):
        encode(x)
        if config.topology == "strong_default" and config.rotation == "rot":
            qml.StronglyEntanglingLayers(weights[:active_layers], wires=wires)
        else:
            for layer in range(active_layers):
                for i in wires:
                    angles = weights[layer, i]
                    if config.rotation == "rot":
                        qml.Rot(*angles, wires=i)
                    else:
                        qml.RY(angles[0], wires=i)
                        if config.rotation == "ry_rz":
                            qml.RZ(angles[1], wires=i)
                for pair in connections(config.topology, layer):
                    qml.CNOT(wires=pair)
        return qml.expval(qml.PauliZ(0))
    return node


def resources(config, node, weights, n_features):
    import pennylane as qml
    tape = qml.workflow.construct_tape(node)(weights, np.zeros(n_features))
    ops = []
    for op in tape.operations:
        if op.name in ("AngleEmbedding", "StronglyEntanglingLayers"):
            ops.extend(op.decomposition())
        else:
            ops.append(op)
    counts, depths = {}, {}
    for op in ops:
        counts[op.name] = counts.get(op.name, 0) + 1
        depth = 1 + max((depths.get(w, 0) for w in op.wires), default=0)
        for wire in op.wires:
            depths[wire] = depth
    return dict(parameters=config.layers * 4 * config.angles, encoding_stages=1, gate_counts=counts,
                entangling_gates=sum(counts.get(g, 0) for g in ("CNOT", "IsingZZ")),
                depth=max(depths.values(), default=0),
                counting_basis="Rot counted as one local gate; native-device decomposition differs")
