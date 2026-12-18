import os
from _heapq import heappush, heappop

INF = 1 << 62
WMASK = (1 << 20) - 1  # weights are <= 1_000_000 < 2**20


def solve(data):
    # Parse every integer in one C-speed pass.
    it = list(map(int, data.split()))
    if not it:
        return b""
    t = it[0]
    idx = 1
    out = []
    push = heappush
    pop = heappop
    for _ in range(t):
        n = it[idx]
        m = it[idx + 1]
        s = it[idx + 2]
        idx += 3
        hubs = it[idx:idx + s]
        idx += s
        if s == n:
            idx += 3 * m
            out.append(f"{n} 0")
            continue
        if m == 0:
            out.append(f"{s} 0")
            continue
        end = idx + 3 * m
        us = it[idx:end:3]
        vs = it[idx + 1:end:3]
        ws = it[idx + 2:end:3]
        idx = end
        maxw = max(ws)
        adj = [[] for _ in range(n)]
        if m > 2 * n * n:
            # Dense small map: collapse parallel roads to the minimum
            # weight per ordered pair before running Dijkstra.
            mat = [INF] * (n * n)
            for u, v, w in zip(us, vs, ws):
                k = u * n + v
                if w < mat[k]:
                    mat[k] = w
            for u in range(n):
                adj[u] = [(v << 20) | w
                          for v, w in enumerate(mat[u * n:(u + 1) * n])
                          if w < INF]
        else:
            # Packed edge: (target << 20) | weight. Self-loops are kept;
            # with w >= 0 they can never improve a distance.
            for u, v, w in zip(us, vs, ws):
                adj[u].append((v << 20) | w)
        dist = [INF] * n
        count = 0
        total = 0
        if maxw <= 64 and m >= 3 * n:
            # Dial's algorithm with a circular bucket array. Queued
            # distances always lie within [cur, cur + maxw], so
            # maxw + 1 buckets suffice; a bytearray flag per bucket
            # lets us jump over empty stretches with a C-speed find.
            size = maxw + 1
            buckets = [[] for _ in range(size)]
            flags = bytearray(size)
            pending = 0
            for h in hubs:
                dist[h] = 0
                buckets[0].append(h)
                pending += 1
            flags[0] = 1
            cur = 0
            bi = 0
            while pending:
                b = buckets[bi]
                if not b:
                    nxt = flags.find(1, bi)
                    if nxt < 0:
                        nxt = flags.find(1)
                        cur += size - bi + nxt
                    else:
                        cur += nxt - bi
                    bi = nxt
                    continue
                while b:
                    u = b.pop()
                    pending -= 1
                    if dist[u] != cur:
                        continue
                    count += 1
                    total += cur
                    if count == n:
                        pending = 0
                        break
                    for e in adj[u]:
                        v = e >> 20
                        w = e & WMASK
                        nd = cur + w
                        if nd < dist[v]:
                            dist[v] = nd
                            nb = bi + w
                            if nb >= size:
                                nb -= size
                            buckets[nb].append(v)
                            flags[nb] = 1
                            pending += 1
                flags[bi] = 0
                cur += 1
                bi += 1
                if bi == size:
                    bi = 0
        else:
            # Multi-source Dijkstra; heap entries are packed ints
            # (distance << 13) | node, since n <= 5000 < 2**13.
            heap = []
            for h in hubs:
                dist[h] = 0
                push(heap, h)
            while heap:
                cur = pop(heap)
                d = cur >> 13
                u = cur & 8191
                if d != dist[u]:
                    continue
                count += 1
                total += d
                if count == n:
                    break
                for e in adj[u]:
                    v = e >> 20
                    nd = d + (e & WMASK)
                    if nd < dist[v]:
                        dist[v] = nd
                        push(heap, (nd << 13) | v)
        out.append(f"{count} {total}")
    return ("\n".join(out) + "\n").encode()


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    name = None
    try:
        for entry in os.listdir(in_dir):
            if entry.endswith(".in"):
                name = entry
                break
    except OSError:
        name = None
    if name is None:
        # Local-test fallback only; the grader always provides a file.
        import sys
        data = sys.stdin.buffer.read()
        if data:
            sys.stdout.buffer.write(solve(data))
        return
    with open(os.path.join(in_dir, name), "rb") as f:
        data = f.read()
    result = solve(data)
    try:
        os.makedirs(out_dir, exist_ok=True)
    except OSError:
        pass
    with open(os.path.join(out_dir, name[:-3] + ".out"), "wb") as f:
        f.write(result)


if __name__ == "__main__":
    main()
