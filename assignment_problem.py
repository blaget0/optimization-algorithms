import networkx as nx
import numpy as np
from collections import deque
from scipy.sparse import csr_matrix


# hungarian algorithm

def get_equality_graph(G, prices):
  equality_edges = []
  for edge in G.edges(data=True):
    if prices[edge[0]] + prices[edge[1]] == edge[2]['weight']:
      equality_edges.append(edge)

  equality = nx.from_edgelist(equality_edges)

  return equality

def bfs_augmented_path(G, matching_edges, left):
  matching_vertices = set(np.unique(matching_edges).tolist())
  non_matching_v = list(set(G.nodes()) - set(matching_vertices))

  for start_vertex in non_matching_v:
    visited = set([start_vertex])
    matching_flag = -1
    path = []
    q = deque([(start_vertex, path, matching_flag)])

    while q:
      vertex, path, matching_flag = q.popleft()
      edges = list(G.edges(vertex))

      for edge in edges:
        if edge[1] in visited:
          continue
        if (has_edge(matching_edges, edge) and matching_flag == 1) or (not(has_edge(matching_edges, edge)) and matching_flag == -1):
          visited.add(edge[1])
          new_path = path + [edge]
          q.appendleft((edge[1], path + [edge], - matching_flag))

          if edge[1] not in matching_vertices and edge[1] in left:
            return new_path

  return None

def bfs_get_reachable(G, matching_edges, unmatched_left, left):
    matching_dict = {}
    for u, v in matching_edges:
        matching_dict[u] = v
        matching_dict[v] = u

    left_reachable = set()
    right_reachable = set()

    for start in unmatched_left:
        queue = deque([start])
        left_reachable.add(start)

        while queue:
            u = queue.popleft()

            for v in G.neighbors(u):
                if v not in right_reachable:
                    right_reachable.add(v)

                    if v in matching_dict:
                        w = matching_dict[v]
                        if w not in left_reachable:
                            left_reachable.add(w)
                            queue.append(w)
    return left_reachable, right_reachable

def improve_matching(G, matching_edges, left):
  while True:
    augmented_path = bfs_augmented_path(G, matching_edges, left)

    if augmented_path == None:
      break

    for edge in augmented_path:
      if has_edge(matching_edges, edge):
        if edge in matching_edges:
          matching_edges.remove(edge)
        else:
          matching_edges.remove((edge[1], edge[0]))
      else:
        matching_edges.append(edge)

  return matching_edges

def has_edge(edge_list, edge):
  edge_set = set(edge_list)
  return (edge[0], edge[1]) in edge_set or (edge[1], edge[0]) in edge_set

def get_matching_sum(G, edge_list):
  length = 0
  for edge in edge_list:
    length += G.get_edge_data(edge[0],edge[1])['weight']
  return length



def hungarian(M):
  sparse_M = csr_matrix(M)
  G = nx.algorithms.bipartite.matrix.from_biadjacency_matrix(sparse_M, create_using=nx.Graph())

  left = {n for n, d in G.nodes(data=True) if d['bipartite'] == 0}
  right = {n for n, d in G.nodes(data=True) if d['bipartite'] == 1}
  vertices = set(G.nodes())

  prices = dict()
  for vertex in left:
    edges = list(G.edges(vertex, data=True))
    prices[vertex] = min(edges, key = lambda x: x[2]['weight'])[2]['weight']

  for vertex in right:
    prices[vertex] = 0

  total_node_price = sum(list(prices.values()))
  equality = get_equality_graph(G, prices)
  matching_edges = []

  matching_edges = improve_matching(equality, matching_edges, left)
  matching_sum = get_matching_sum(G, matching_edges)

  while total_node_price > matching_sum:
    equality_vertices = set(equality.nodes())
    matching_vertices = set(np.unique(matching_edges).tolist())
    non_matching_vertices = equality_vertices - matching_vertices
    unmatched_left = non_matching_vertices & left

    left_reachable, right_reachable = bfs_get_reachable(equality, matching_edges, unmatched_left, left)

    """
    delta = float('inf')
    for u in S:
        for v in right:
            if v not in T:
                slack = G[u][v]['weight'] - prices[u] - prices[v]
                if slack < delta:
                    delta = slack
    """
    delta = 1
    for u in left_reachable:
        prices[u] += delta
    for v in right_reachable:
        prices[v] -= delta

    total_node_price = sum(list(prices.values()))
    equality = get_equality_graph(G, prices)

    matching_edges = improve_matching(equality, matching_edges, left)
    matching_sum = get_matching_sum(G, matching_edges)

  return matching_edges, matching_sum


# branch and bound (dynamic programming)

def branch_and_bound(M, assignments, cost, step):
  global bound
  if step == 0:
    bound = float("inf")

  if cost > bound:
    return [], float("inf")

  n = M.shape[0]
  remainder = list(set(range(n)) - set(assignments))
  if step == n-1:
    return assignments + remainder, cost + M[step, remainder[0]]

  min_cost = float("inf")
  best_assignment = []
  remainder.sort(key = lambda x: M[step, x])

  for job in remainder:
    result = branch_and_bound(M, assignments+[job], cost+M[step, job], step+1)
    if result[1] < min_cost:
      min_cost = result[1]
      bound = min(bound, min_cost)
      best_assignment = result[0]

  return best_assignment, min_cost