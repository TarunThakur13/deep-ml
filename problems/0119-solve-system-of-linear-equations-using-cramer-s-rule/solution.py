import numpy as np

def determinant(matrix: list[list[float]]) -> float:
    n = len(matrix)
    if n == 1:
        return float(matrix[0][0])
    if n == 2:
        return float(matrix[0][0] * matrix[1][1] - matrix[0][1] * matrix[1][0])

    total = 0.0
    for col in range(n):
        pivot = matrix[0][col]
        if pivot == 0:
            continue
        minor = [row[:col] + row[col + 1 :] for row in matrix[1:]]
        sign = -1.0 if (col % 2) else 1.0
        total += sign * pivot * determinant(minor)
    return total

def cramers_rule(A, b):
    # Your code here
    n = len(A)
    if n == 0 or len(b) != n or any(len(row) != n for row in A):
        return -1

    det_A = determinant(A)
    if abs(det_A) <= 0:
        return -1

    solution = []
    for col in range(n):
        A_col = [row[:] for row in A]
        for row_idx in range(n):
            A_col[row_idx][col] = b[row_idx]
        solution.append(determinant(A_col) / det_A)

    return solution
    pass