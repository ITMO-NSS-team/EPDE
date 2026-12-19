"""Public EPDE imports, resolved when first used."""
from importlib import import_module as _import_module
from sys import modules as _modules

_EXPORTS = {
    'EpdeSearch': '.interface.interface',
    'EpdeMultisample': '.interface.interface',
    'SearchConfig': '.interface.search_config',
    'load_search_config': '.interface.search_config',
    'Logger': '.interface.logger',
    'translate_equation': '.interface.equation_translator',
    'CustomTokens': '.interface.prepared_tokens',
    'CacheStoredTokens': '.interface.prepared_tokens',
    'ExternalDerivativesTokens': '.interface.prepared_tokens',
    'GridTokens': '.interface.prepared_tokens',
    'TrigonometricTokens': '.interface.prepared_tokens',
    'PhasedSine1DTokens': '.interface.prepared_tokens',
    'TrajectoryData': '.interface.data',
    'read_trajectories_csv': '.interface.data',
    'DiscoveryResult': '.interface.results',
    'MultisampleIntersection': '.multisample',
    'RecordEvaluator': '.multisample',
    'StructuralIntersector': '.multisample',
    'CoefficientIntersector': '.multisample',
    'coupled_test': '.multisample',
    'NoiseScale': '.multisample',
    'holm_decisions': '.multisample',
}
# These modules were also available as attributes of the top-level package.
_SUBMODULES = (
    'interface', 'cache', 'structure', 'decorators', 'preprocessing', 'solver',
    'supplementary', 'evaluators', 'globals', 'optimizers', 'operators', 'integrate',
)
__all__ = (*_EXPORTS, *_SUBMODULES)


def __getattr__(name):
    if name in _EXPORTS:
        value = getattr(_import_module(_EXPORTS[name], __name__), name)
        setattr(_modules[__name__], name, value)
        return value
    if name in _SUBMODULES:
        return _import_module(f'.{name}', __name__)
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')


def __dir__():
    return sorted(set(vars(_modules[__name__])) | set(__all__))
