"""Structure-first comparisons across physical records."""
from .structure import StructuralIntersector
from .fit import CoefficientIntersector, RecordEvaluator
from .discovery import MultisampleIntersection

__all__ = ("StructuralIntersector", "CoefficientIntersector", "RecordEvaluator",
           "MultisampleIntersection")
