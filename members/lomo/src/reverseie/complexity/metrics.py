from __future__ import annotations

import math
from collections import Counter, deque

from .dependency_parser import ParsedDocument

DEPTH_CAP = 5
DISTANCE_CAP = 8
CLAUSE_CAP = 3
CLAUSE_RELATIONS = {"acl", "acl:relcl", "advcl", "ccomp", "xcomp", "csubj", "conj"}


def token_indices_for_span(document: ParsedDocument, start: int, end: int) -> tuple[int, ...]:
    indices = tuple(token.index for token in document.tokens if token.start < end and token.end > start)
    if not indices:
        return ()
    sentences = {document.tokens[index].sentence for index in indices}
    return indices if len(sentences) == 1 else ()


def _graph(document: ParsedDocument) -> dict[int, set[int]]:
    graph = {token.index: set() for token in document.tokens}
    for token in document.tokens:
        if token.head != token.index and document.tokens[token.head].sentence == token.sentence:
            graph[token.index].add(token.head)
            graph[token.head].add(token.index)
    return graph


def neighborhood(document: ParsedDocument, anchors: tuple[int, ...], radius: int = 2) -> set[int]:
    graph, found = _graph(document), set(anchors)
    queue = deque((anchor, 0) for anchor in anchors)
    while queue:
        node, distance = queue.popleft()
        if distance == radius:
            continue
        for neighbor in graph[node]:
            if neighbor not in found:
                found.add(neighbor)
                queue.append((neighbor, distance + 1))
    return found


def dependency_entropy(document: ParsedDocument, nodes: set[int]) -> float:
    counts = Counter(document.tokens[index].dependency for index in nodes)
    if len(counts) <= 1:
        return 0.0
    total = sum(counts.values())
    entropy = -sum((count / total) * math.log(count / total) for count in counts.values())
    return min(max(entropy / math.log(len(counts)), 0.0), 1.0)


def dependency_depth(document: ParsedDocument, anchors: tuple[int, ...], cap: int = DEPTH_CAP) -> float:
    distances = []
    for anchor in anchors:
        node, distance, seen = anchor, 0, set()
        while document.tokens[node].head != node and node not in seen:
            seen.add(node)
            node = document.tokens[node].head
            distance += 1
        distances.append(distance)
    return min((sum(distances) / len(distances)) / cap, 1.0) if distances else 0.0


def clause_complexity(document: ParsedDocument, nodes: set[int], cap: int = CLAUSE_CAP) -> float:
    # spaCy English uses Universal Dependencies-style labels, including acl,
    # advcl, ccomp, xcomp, csubj and conj. acl:relcl is retained for UD parsers.
    count = sum(document.tokens[index].dependency in CLAUSE_RELATIONS for index in nodes)
    return min(count / cap, 1.0)


def _shortest(graph: dict[int, set[int]], left: tuple[int, ...], right: tuple[int, ...]) -> int | None:
    targets, queue, visited = set(right), deque((node, 0) for node in left), set(left)
    while queue:
        node, distance = queue.popleft()
        if node in targets:
            return distance
        for neighbor in graph[node]:
            if neighbor not in visited:
                visited.add(neighbor)
                queue.append((neighbor, distance + 1))
    return None


def target_distance(document: ParsedDocument, anchors: list[tuple[int, ...]], cap: int = DISTANCE_CAP) -> tuple[float, bool]:
    graph, distances = _graph(document), []
    for index, left in enumerate(anchors):
        for right in anchors[index + 1:]:
            if document.tokens[left[0]].sentence != document.tokens[right[0]].sentence:
                continue
            distance = _shortest(graph, left, right)
            if distance is not None:
                distances.append(distance)
    return (min((sum(distances) / len(distances)) / cap, 1.0), True) if distances else (0.0, False)
