import matplotlib.pyplot as plt
import numpy as np
import itertools
import scipy

# graphical method

def draw_line(line, color):
  direction = np.array([-line[1], line[0]])
  x_intercept = np.array([0, -line[2] / line[1]])

  p1 = x_intercept + direction * 20
  p2 = x_intercept - direction * 20

  x = [p1[0], p2[0]]
  y = [p1[1], p2[1]]
  plt.plot(x, y, color=color)
  return 1

def draw_levels(func, constraints, color):
  normal = func[:-1]
  direction = np.array([-normal[1], normal[0]])

  for combo in itertools.combinations(constraints, r=2):
    m = np.vstack([combo[0], combo[1]])
    a = m[:, :-1]
    b = -m[:, -1]

    intersection = scipy.linalg.solve(a, b)
    print(intersection)
    p1 = intersection + direction * 20
    p2 = intersection - direction * 20

    x = [p1[0], p2[0]]
    y = [p1[1], p2[1]]

    plt.plot(x, y, color=color)

  return 1

def draw_graph(func, constraints):
  plt.axvline(0, c='black')
  plt.axhline(0, c='black')

  for constraint in constraints:
    if constraint[1] < 0:
      draw_line(constraint, 'green')
    else:
      draw_line(constraint, 'red')

  draw_line(func, 'purple')
  draw_levels(func, constraints, 'blue')

  plt.xlim(0, 13)
  plt.ylim(0, 13)
  plt.grid(True)
  plt.show()

  return


# simplex method

def row_elimination(x, i, j, col):
  if x[i, col] != 1:
    x[i, :] =  x[i, :] / x[i, col]

  x[j, :] = x[j, :] - (x[i, :] * x[j, col])
  return x

def get_simplex_matrix(func, constraints):
  shape = constraints.shape
  a = constraints[:, :-1]
  b = constraints[:, -1][:, np.newaxis]
  W = np.eye(shape[0])
  last_row = np.array((-func[:-1]).tolist() + [0] * shape[0] + [func.tolist()[-1]])[np.newaxis, :]
  matrix = np.concatenate([a, W, b], axis=1)
  matrix = np.concatenate([matrix, last_row], axis=0)

  return matrix

def simplex(func, constraints):
  shape = constraints.shape
  matrix = get_simplex_matrix(func, constraints)
  while True:
    obj_row = matrix[-1, :-1]
    if np.all(obj_row >= 0): break

    key_column = np.argmin(obj_row)
    gamma = matrix[:, -1] / np.clip(matrix[:, key_column], 1e-10, None)

    key_row = gamma[:-1].argmin(axis=0)
    for row in range(0, shape[0]+1):
      if row == key_row: continue
      matrix = row_elimination(matrix, key_row, row, key_column)

  print(matrix)
  y = float(matrix[-1,-1])
  x = [float(matrix[np.flatnonzero(matrix[:, i])[0], -1])  for i in range(0, shape[1]-1)]
  return y, x