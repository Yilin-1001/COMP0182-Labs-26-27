import importlib

MODULES = ["model", "eventlog", "geometry", "grid_builder", "validity", "executor_core",
           "adg", "baselines", "env_2d", "benchmark", "dqn_vdn", "ros2_executor"]


def test_every_module_imports():
    for name in MODULES:
        importlib.import_module(f"marl_swap.{name}")
