"""Verify the public API from interpreters with no EPDE imports."""
import json
from pathlib import Path
import subprocess
import sys
from textwrap import dedent


def run_fresh(code, *args):
    subprocess.run([sys.executable, '-B', '-c', dedent(code), *args],
                   cwd=Path(__file__).resolve().parents[2], check=True)


def test_reading_a_saved_result_loads_only_the_result_dependencies(tmp_path):
    tied = [{'id': i, 'objectives': [0., 1.]} for i in (0, 1)]
    dominated = {'id': 2, 'objectives': [1., 1.]}
    path = tmp_path / 'result.json'
    path.write_text(json.dumps(dict(schema_version=2, mode='multiobjective',
        levels=[[dominated], tied], ranked=[], variable_fronts={}, measurements=[],
        candidate_history={'systems': [*tied, dominated], 'cumulative_front_ids': [0, 1]})))
    run_fresh("""
        import sys
        import epde
        assert 'EpdeSearch' in dir(epde)
        assert 'epde.interface.interface' not in sys.modules
        from epde import DiscoveryResult
        from epde.interface.results import DiscoveryResult as implementation
        assert DiscoveryResult is implementation
        result = DiscoveryResult.load(sys.argv[1])
        assert result.front == result.cumulative_front == [
            {'id': i, 'objectives': [0., 1.]} for i in (0, 1)]
        heavy = ('torch', 'epde.interface.interface', 'epde.operators', 'epde.optimizers.nsga',
                 'epde.optimizers.moeadd', 'epde.optimizers.single_criterion',
                 'epde.preprocessing', 'epde.solver')
        assert set(heavy).isdisjoint(sys.modules)
    """, path)


def test_public_imports_resolve_to_the_defining_objects_with_tokens_imported_first():
    run_fresh("""
        from epde import CustomTokens
        from epde import *
        import epde
        from importlib import import_module
        exports = {
            'interface': ('EpdeSearch', 'EpdeMultisample'),
            'search_config': ('SearchConfig', 'load_search_config'),
            'logger': ('Logger',),
            'equation_translator': ('translate_equation',),
            'prepared_tokens': ('CustomTokens', 'CacheStoredTokens', 'ExternalDerivativesTokens',
                                'GridTokens', 'TrigonometricTokens', 'PhasedSine1DTokens'),
            'data': ('TrajectoryData', 'read_trajectories_csv'),
            'results': ('DiscoveryResult',),
        }
        for module, names in exports.items():
            definition = import_module('epde.interface.' + module)
            for name in names:
                assert vars()[name] is getattr(definition, name) is getattr(epde, name)
        for name in ('interface', 'cache', 'structure', 'decorators', 'preprocessing', 'solver',
                     'supplementary', 'evaluators', 'globals', 'optimizers', 'operators', 'integrate'):
            assert vars()[name] is import_module('epde.' + name)
    """)
