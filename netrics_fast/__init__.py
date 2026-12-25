"""
netrics-fast: Memory-efficient dyadic regression with DR_bc standard errors.

Say we have a million pairs and just a few thousand people. We can add the scores to each
person’s total as we go along. We never have to keep all n×K entries. For Graham’s
bias-corrected dyadic-robust variance (forthcoming, Handbook of Econometrics) I do the
scatter-add Hajek projection in chunks in O(nK) operations.
"""

from .dyadic_regression import dyadic_regression
from .print_coef import print_coef

__all__ = ["dyadic_regression", "print_coef"]
__version__ = "0.1.0"
