import heapq


def parcel_sort_key(parcel):
    return (
        parcel["priority"],
        parcel["deadline"],
        -parcel["value"],
        parcel["parcel_id"],
    )


def merge_sort(parcels):
    if len(parcels) <= 1:
        return list(parcels)

    mid = len(parcels) // 2
    left_half = merge_sort(parcels[:mid])
    right_half = merge_sort(parcels[mid:])
    return _merge(left_half, right_half)


def _merge(left, right):
    result = []
    i = 0
    j = 0

    while i < len(left) and j < len(right):
        if parcel_sort_key(left[i]) <= parcel_sort_key(right[j]):
            result.append(left[i])
            i += 1
        else:
            result.append(right[j])
            j += 1

    while i < len(left):
        result.append(left[i])
        i += 1
    while j < len(right):
        result.append(right[j])
        j += 1

    return result


def insertion_sort(parcels):
    arr = list(parcels)
    for i in range(1, len(arr)):
        current = arr[i]
        current_key = parcel_sort_key(current)
        j = i - 1
        while j >= 0 and parcel_sort_key(arr[j]) > current_key:
            arr[j + 1] = arr[j]
            j -= 1
        arr[j + 1] = current
    return arr


def knapsack_dp(parcels, capacity):
    if capacity < 0:
        raise ValueError("Capacity cannot be negative.")

    n = len(parcels)
    dp = [[0] * (capacity + 1) for _ in range(n + 1)]

    for i in range(1, n + 1):
        wt = parcels[i - 1]["weight"]
        val = parcels[i - 1]["value"]

        for w in range(capacity + 1):
            skip_value = dp[i - 1][w]

            if wt <= w:
                take_value = dp[i - 1][w - wt] + val
                dp[i][w] = max(skip_value, take_value)
            else:
                dp[i][w] = skip_value

    selected = []
    rejected = []
    w = capacity

    for i in range(n, 0, -1):
        parcel = parcels[i - 1]
        if dp[i][w] != dp[i - 1][w]:
            selected.append(parcel)
            w -= parcel["weight"]
        else:
            rejected.append(parcel)

    selected.reverse()
    rejected.reverse()

    total_weight = sum(p["weight"] for p in selected)
    total_value = sum(p["value"] for p in selected)
    return selected, rejected, total_weight, total_value, dp


def knapsack_greedy(parcels, capacity):
    ranked = sorted(parcels, key=lambda p: p["value"] / p["weight"], reverse=True)
    selected = []
    used_weight = 0

    for parcel in ranked:
        if used_weight + parcel["weight"] <= capacity:
            selected.append(parcel)
            used_weight += parcel["weight"]

    total_value = sum(p["value"] for p in selected)
    return selected, used_weight, total_value


def dijkstra(graph, start):
    if start not in graph:
        raise ValueError(f"Start node '{start}' not found in graph.")

    dist = {node: float("inf") for node in graph}
    parent = {node: None for node in graph}
    dist[start] = 0.0
    pq = [(0.0, start)]

    while pq:
        curr_dist, u = heapq.heappop(pq)

        if curr_dist > dist[u]:
            continue

        for v, weight in graph[u].items():
            if weight < 0:
                raise ValueError("Dijkstra does not support negative edge weights.")
            new_dist = curr_dist + weight
            if new_dist < dist[v]:
                dist[v] = new_dist
                parent[v] = u
                heapq.heappush(pq, (new_dist, v))

    return dist, parent


def get_path(parent, start, target):
    if start == target:
        return [start]
    if parent.get(target) is None:
        return []

    path = []
    curr = target
    while curr is not None:
        path.append(curr)
        if curr == start:
            break
        curr = parent.get(curr)

    if path[-1] != start:
        return []
    path.reverse()
    return path


def nearest_neighbor_tsp(graph, depot, destinations):
    stops = [depot]
    for dest in destinations:
        if dest not in stops:
            stops.append(dest)

    if len(stops) <= 1:
        return [depot], [], [depot], 0.0

    all_dist = {}
    all_parent = {}
    for stop in stops:
        all_dist[stop], all_parent[stop] = dijkstra(graph, stop)

    unvisited = stops[1:]
    visit_order = [depot]
    current = depot

    while unvisited:
        best_stop = None
        best_dist = float("inf")
        for candidate in unvisited:
            d = all_dist[current][candidate]
            if d < best_dist:
                best_dist = d
                best_stop = candidate

        if best_stop is None:
            raise ValueError(f"Cannot reach remaining stops {unvisited} from '{current}'.")

        unvisited.remove(best_stop)
        visit_order.append(best_stop)
        current = best_stop

    visit_order.append(depot)

    legs = []
    full_route = [depot]
    total_distance = 0.0

    for i in range(len(visit_order) - 1):
        u = visit_order[i]
        v = visit_order[i + 1]
        leg_dist = all_dist[u][v]
        via_path = get_path(all_parent[u], u, v)
        legs.append((u, v, leg_dist, via_path))
        total_distance += leg_dist
        full_route.extend(via_path[1:])

    return visit_order, legs, full_route, total_distance
