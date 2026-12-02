from collections import deque
from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass

Edge = tuple[str, str]
Adjacency = Mapping[str, tuple[str, ...]]


def build_successors(node_ids: Iterable[str], edges: Iterable[Edge]) -> dict[str, tuple[str, ...]]:
    acc: dict[str, dict[str, None]] = {n: {} for n in node_ids}
    for source, target in edges:
        if source in acc and target in acc:
            acc[source].setdefault(target, None)
    return {n: tuple(targets) for n, targets in acc.items()}


def build_predecessors(node_ids: Iterable[str], edges: Iterable[Edge]) -> dict[str, tuple[str, ...]]:
    return build_successors(node_ids, ((target, source) for source, target in edges))


@dataclass(frozen=True)
class TopologicalResult:
    order: tuple[str, ...]
    remaining: frozenset[str]

    @property
    def is_acyclic(self) -> bool:
        return not self.remaining


def topological_order(node_ids: Iterable[str], edges: Iterable[Edge]) -> TopologicalResult:
    ids = tuple(dict.fromkeys(node_ids))
    edge_list = list(edges)
    successors = build_successors(ids, edge_list)
    predecessors = build_predecessors(ids, edge_list)
    indegree = {n: len(predecessors[n]) for n in ids}

    queue = deque(n for n in ids if indegree[n] == 0)
    order: list[str] = []
    while queue:
        node = queue.popleft()
        order.append(node)
        for nxt in successors[node]:
            indegree[nxt] -= 1
            if indegree[nxt] == 0:
                queue.append(nxt)

    remaining = frozenset(n for n in ids if indegree[n] > 0)
    return TopologicalResult(order=tuple(order), remaining=remaining)


def reachable(starts: Iterable[str], adjacency: Adjacency) -> frozenset[str]:
    seen: set[str] = set()
    queue: deque[str] = deque()
    for start in starts:
        if start in adjacency and start not in seen:
            seen.add(start)
            queue.append(start)
    while queue:
        node = queue.popleft()
        for nxt in adjacency[node]:
            if nxt not in seen:
                seen.add(nxt)
                queue.append(nxt)
    return frozenset(seen)


def ancestors_map(order: Iterable[str], predecessors: Adjacency) -> dict[str, frozenset[str]]:
    result: dict[str, frozenset[str]] = {}
    for node in order:
        acc: set[str] = set()
        for pred in predecessors.get(node, ()):
            acc.add(pred)
            acc |= result.get(pred, frozenset())
        result[node] = frozenset(acc)
    return result


def find_cycle(remaining: Collection[str], predecessors: Adjacency) -> tuple[str, ...]:
    rem = set(remaining)
    if not rem:
        return ()
    path: list[str] = []
    index: dict[str, int] = {}
    current = min(rem)
    while current not in index:
        index[current] = len(path)
        path.append(current)
        candidates = [p for p in predecessors.get(current, ()) if p in rem]
        if not candidates:
            return ()
        current = min(candidates)

    forward = list(reversed(path[index[current]:]))
    start = forward.index(min(forward))
    forward = forward[start:] + forward[:start]
    return (*forward, forward[0])