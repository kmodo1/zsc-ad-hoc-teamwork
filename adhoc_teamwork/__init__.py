"""Adaptive ensemble weighting for zero-shot ad-hoc teamwork (CMSC673 project).

A population of frozen coordination policies is combined into one agent whose
weights depend on the observed behavior of its current partner. See the README and
``docs/`` at the repository root.

Usage:
    import adhoc_teamwork            # needs only the standard library
    from adhoc_teamwork.ensemble.adaptive_ensemble_agent import AdaptiveEnsembleAgent
"""
