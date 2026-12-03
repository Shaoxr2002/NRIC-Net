"""Official BDA and NRIC-Net entry points only."""
from importlib import import_module

TRAINERS = {
    "bda": ("changedetection.tasks.bda", "BDATrainer"),
    "nric": ("changedetection.tasks.nric", "NRICTrainer"),
}
INFERERS = {"bda": ("changedetection.tasks.bda", "BDAInferer")}

def _load_entry(entry):
    module_name, attr_name = entry
    return getattr(import_module(module_name), attr_name)

def get_trainer(task_name):
    return _load_entry(TRAINERS[task_name])

def get_inferer(task_name):
    return _load_entry(INFERERS[task_name])
