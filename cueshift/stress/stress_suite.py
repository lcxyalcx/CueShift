"""Register the harder diagnostic pairs independently of the original benchmark."""

from importlib import import_module

PAIRS = (
    ("CueLit", "CueFlash"),
    ("StaticGate", "ShiftGate"),
    ("SingleSlip", "DoubleSlip"),
    ("BudgetWide", "BudgetTight"),
)
TASKS = {}
LIMITS = {}
registry = {}

for name in ("stress_cues", "stress_gate", "stress_fault"):
    module = import_module(f".{name}", __package__)
    for task, instruction in module.TASKS.items():
        TASKS[task] = instruction
        LIMITS[task] = module.LIMITS[task]
        registry[task] = module
