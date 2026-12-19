"""Structure-first comparisons across physical records."""
from .structure import StructuralIntersector
from .fit import CoefficientIntersector, RecordEvaluator
from .discovery import MultisampleIntersection
from .coupled import NoiseScale, coupled_test, holm_decisions

__all__ = ("StructuralIntersector", "CoefficientIntersector", "RecordEvaluator",
           "MultisampleIntersection", "NoiseScale", "coupled_test", "holm_decisions")
