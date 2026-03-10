import networkx as nx
import numpy as np
import heapq

class UnionFind():
  def __init__(self, n):
    self.parents = list(range(n))

  def find(self, i):
    if self.parents[i] == i:
      return i
    else:
      return self.find(self.parents[i])

  def union(self, i, j):
    irep = self.find(i)
    jrep = self.find(j)

    self.parents[irep] = jrep

    return 1

node_labels = {i: chr(65 + i) for i in range(50)}

# dijkstras shortest path algorithm

def dijkstra(G, start, end):
  G = nx.relabel_nodes(G, node_labels)

  nodes = list(G.nodes())
  n = len(nodes)
  visited = []
  prev = dict()
  dist = dict()

  Q = []
  heapq.heappush(Q, (0, start))

  for i in range(n):
    prev[nodes[i]] = None
    dist[nodes[i]] = np.inf

  dist[start] = 0

  while Q:
    vertex = heapq.heappop(Q)[1]
    visited.append(vertex)

    for neighbor in G.neighbors(vertex):
      new_dist = dist[vertex] + G[vertex][neighbor]['weight']

      if new_dist < dist[neighbor]:
        dist[neighbor] = new_dist
        prev[neighbor] = vertex

      if neighbor not in visited:
        heapq.heappush(Q, (dist[neighbor], neighbor))

  shortest_path_length = dist[end]

  return prev, dist, shortest_path_length


def get_path(prev, start, end):
  path = end
  cur = end
  while prev[cur] is not None:
    next = prev[cur]
    path = next + path
    cur = next

  return path

def get_path_length(G, path):
  G = nx.relabel_nodes(G, node_labels)

  length = 0

  for i in range(0, len(path)-1):
    length += G[path[i]][path[i+1]]['weight']

  return length


# kruskals minimum spanning tree algorithm

def kruskal(G):
  n = len(G.nodes)
  uf = UnionFind(n)
  resulting_edges = []

  sorted_edges = sorted(list(G.edges(data=True)), key = lambda x: x[2]['weight'])

  for edge in sorted_edges:
    irep = uf.find(edge[0])
    jrep = uf.find(edge[1])
    if irep != jrep:
      uf.union(irep, jrep)
      resulting_edges.append(edge)

  return resulting_edges