"""Minimum Vertex Cover: Fast Exact Graph Kernel.

Reads a batch of up to 64 undirected graphs (N <= 40 each) from
/input/<id>.in and writes the exact minimum vertex cover size of each
graph to /output/<id>.out, one integer per line. The directories come
from MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR when set (the process
driver's stand-ins for the /input and /output mounts), else /input
and /output; falls back to stdin/stdout when no input directory
exists, and to argv paths for local runs.

Speed plan (least CPU among exact entries wins):
  * minimum vertex cover = N - maximum independent set, and a maximum
    independent set is a maximum clique of the complement graph, found
    by bitmask branch and bound (BBMC): greedy colouring of the
    candidate set bounds the clique still reachable, vertices are
    tried in reverse colour order, and a branch dies as soon as
    depth + colour cannot beat the incumbent;
  * the colouring runs on the original adjacency (a colour class of
    the complement is a clique of the original), so one bitmask AND
    per vertex extends a class;
  * connected components are solved apart (independent sets add over
    components), which collapses disjoint unions;
  * degree-0/1 vertices are taken into the independent set at once
    (a leaf can always replace its neighbour), shrinking the core
    before branching;
  * sparse graphs are relabelled by ascending degree, which measurably
    tightens the colouring bound there;
  * sparse bipartite graphs (forests included) are answered by
    Koenig's theorem -- cover size = maximum matching size -- instead
    of branching;
  * whole-file read + one C-level int parse; edges are consumed from
    strided slices of the token list.
"""

import os
import sys

sys.setrecursionlimit(10000)


def alpha_bbmc(adj, cadj, mask):
    """Maximum independent set size within mask (max clique of complement)."""
    best = [0]

    def expand(depth, p):
        # Greedy colouring of p in the complement graph: each colour
        # class is a clique of the original graph, grown by AND-ing
        # with the chosen vertex's neighbourhood.
        order = []
        colors = []
        color = 0
        rest = p
        while rest:
            color += 1
            avail = rest
            while avail:
                lsb = avail & -avail
                v = lsb.bit_length() - 1
                order.append(v)
                colors.append(color)
                rest ^= lsb
                avail ^= lsb
                avail &= adj[v]
        while order:
            if depth + colors.pop() <= best[0]:
                return
            v = order.pop()
            newp = p & cadj[v]
            if newp:
                expand(depth + 1, newp)
            elif depth + 1 > best[0]:
                best[0] = depth + 1
            p ^= 1 << v

    expand(0, mask)
    return best[0]


def bipartite_cover(n, adj):
    """Cover size via Koenig if bipartite, else None."""
    color = [-1] * n
    for s in range(n):
        if color[s] >= 0:
            continue
        color[s] = 0
        stack = [s]
        while stack:
            v = stack.pop()
            nb = adj[v]
            while nb:
                b = nb & -nb
                u = b.bit_length() - 1
                if color[u] < 0:
                    color[u] = color[v] ^ 1
                    stack.append(u)
                elif color[u] == color[v]:
                    return None
                nb ^= b
    match_r = [-1] * n

    def try_k(u, seen):
        nb = adj[u]
        while nb:
            b = nb & -nb
            v = b.bit_length() - 1
            nb ^= b
            if seen[v]:
                continue
            seen[v] = True
            if match_r[v] < 0 or try_k(match_r[v], seen):
                match_r[v] = u
                return True
        return False

    matching = 0
    for u in range(n):
        if color[u] == 0 and adj[u] and try_k(u, [False] * n):
            matching += 1
    return matching


def cover_size(n, adj):
    m_edges = sum(a.bit_count() for a in adj) // 2
    if m_edges <= 3 * n:
        bc = bipartite_cover(n, adj)
        if bc is not None:
            return bc
    if n >= 30 and 2 * m_edges <= 7 * n:
        # Sparse: relabel by ascending degree for a tighter bound.
        order = sorted(range(n), key=lambda v: adj[v].bit_count())
        pos = [0] * n
        for i, v in enumerate(order):
            pos[v] = i
        adj2 = [0] * n
        for i, v in enumerate(order):
            nb = adj[v]
            mm = 0
            while nb:
                b = nb & -nb
                mm |= 1 << pos[b.bit_length() - 1]
                nb ^= b
            adj2[i] = mm
        adj = adj2
    full = (1 << n) - 1
    cadj = [full ^ adj[v] ^ (1 << v) for v in range(n)]
    alpha = 0
    rest = full
    while rest:
        # One connected component, by bitmask flood fill.
        comp = rest & -rest
        frontier = comp
        while frontier:
            nxt = 0
            f = frontier
            while f:
                b = f & -f
                nxt |= adj[b.bit_length() - 1]
                f ^= b
            frontier = nxt & rest & ~comp
            comp |= frontier
        rest ^= comp
        # Take degree-0/1 vertices into the independent set.
        core = comp
        changed = True
        while changed:
            changed = False
            m = core
            while m:
                lsb = m & -m
                m ^= lsb
                if not core & lsb:
                    continue
                nbrs = adj[lsb.bit_length() - 1] & core
                d = nbrs.bit_count()
                if d == 0:
                    alpha += 1
                    core ^= lsb
                    changed = True
                elif d == 1:
                    alpha += 1
                    core &= ~(lsb | nbrs)
                    changed = True
        if core:
            alpha += alpha_bbmc(adj, cadj, core)
    return n - alpha


def solve(data):
    nums = list(map(int, data.split()))
    if not nums:
        return ""
    t = nums[0]
    i = 1
    out = []
    for _ in range(t):
        n = nums[i]
        m = nums[i + 1]
        i += 2
        adj = [0] * n
        seg = nums[i:i + 2 * m]
        i += 2 * m
        for u, v in zip(seg[0::2], seg[1::2]):
            if u != v:
                adj[u] |= 1 << v
                adj[v] |= 1 << u
        out.append(str(cover_size(n, adj)))
    return "\n".join(out) + "\n"


def main():
    argv = sys.argv
    if len(argv) > 1:
        with open(argv[1], "rb") as f:
            data = f.read()
        out_path = argv[2] if len(argv) > 2 else None
    else:
        in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
        names = sorted(os.listdir(in_dir)) if os.path.isdir(in_dir) else []
        if names:
            with open(os.path.join(in_dir, names[0]), "rb") as f:
                data = f.read()
            stem = os.path.splitext(names[0])[0]
            out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
            out_path = os.path.join(out_dir, stem + ".out")
        else:
            data = sys.stdin.buffer.read()
            out_path = None

    text = solve(data)
    if out_path is not None:
        with open(out_path, "w") as f:
            f.write(text)
    else:
        sys.stdout.write(text)


if __name__ == "__main__":
    main()
