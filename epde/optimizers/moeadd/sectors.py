"""Weight-vector associations for one MOEA/D population."""

from epde.optimizers.moeadd.solution_template import get_domain_idx


class _SectorMember:
    """An assigner's view of a solution. Sector writes belong to this membership."""

    def __init__(self, solution, sector=None):
        self.solution = solution
        self.sector = sector

    def __getattr__(self, name):
        return getattr(self.solution, name)

    def set_domain(self, sector):
        self.sector = int(sector)

    def get_domain(self, weights, obj_normalizer=None):
        if self.sector is None:
            self.set_domain(get_domain_idx(self.solution, weights, obj_normalizer))
        return self.sector


class SectorAssignments:
    def __init__(self):
        self._members = {}

    def member(self, solution):
        # Equality compares equations. Two equal individuals can occupy different sectors.
        key = id(solution)
        if key not in self._members:
            self._members[key] = _SectorMember(solution)
        return self._members[key]

    def assigned(self, solution):
        member = self._members.get(id(solution))
        return None if member is None else member.sector

    def get_domain(self, solution, weights, obj_normalizer=None):
        return self.member(solution).get_domain(weights, obj_normalizer)

    def discard(self, solution):
        self._members.pop(id(solution), None)

    def __getstate__(self):
        # Pickle memoizes these population members. Process-local ids must be rebuilt.
        return [(member.solution, member.sector) for member in self._members.values()]

    def __setstate__(self, members):
        self._members = {id(solution): _SectorMember(solution, sector) for solution, sector in members}
