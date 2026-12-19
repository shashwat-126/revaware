"""Calibrated safety net for retention decisions (conformal risk control)."""
from .crc import CRCResult, crc_threshold, unit_loss                     # noqa: F401
from .net import (CalibratedAnalyzer, CalibratedUncertaintyAware, LogReg, collect_rows, fit_model,   # noqa: F401
                  calibrate, group_cv)
