"""RevImpact-Bench: a system-agnostic benchmark of *stored-answer impact* under document revisions."""
from .schema import BENCH_VERSION, validate_item, load_bench, save_bench          # noqa: F401
from .score import score_submission                                                # noqa: F401
