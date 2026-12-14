"""Dialog2Brain: adapting the TRIBE v2 brain encoder to natural conversation.

Every experiment in the paper is declared in ``configs/paper.yaml`` and runs
through one of three entry points: ``linear_ridge`` (linear baselines),
``tribe_finetune`` (fine-tuning), and ``transfer`` (cross-corpus).
"""

__all__ = ["__version__"]
__version__ = "1.0.0"
