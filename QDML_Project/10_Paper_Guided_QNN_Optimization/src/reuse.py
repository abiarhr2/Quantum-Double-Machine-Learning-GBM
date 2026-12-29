"""Read-only imports of audited Experiment 09 components under an isolated name."""
from functools import lru_cache
import importlib.util
import importlib
from pathlib import Path
import sys

HOME = Path(__file__).resolve().parents[1]
SOURCE09 = HOME.parent / "09_Improved_QNN_Architecture_Optimization"


@lru_cache
def exp09(source=SOURCE09):
    source = Path(source).resolve()
    name = "_experiment09_readonly_" + __import__("hashlib").sha256(str(source).encode()).hexdigest()[:12]
    previous = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        if name not in sys.modules:
            spec = importlib.util.spec_from_file_location(name, source / "experiment09" / "__init__.py",
                                                         submodule_search_locations=[str(source / "experiment09")])
            package = importlib.util.module_from_spec(spec)
            sys.modules[name] = package
            spec.loader.exec_module(package)
        return {module: importlib.import_module(name + "." + module)
                for module in ("data", "splits", "evaluation", "storage", "training", "worker")}
    finally:
        sys.dont_write_bytecode = previous
