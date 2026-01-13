# fast_lines.pyx

def generate_lines_cython(list u_indices, list v_indices, list weights_array):
    cdef int n = len(u_indices)
    cdef list result = []
    cdef int i
    cdef str u, v, w

    for i in range(n):
        u = u_indices[i]
        v = v_indices[i]
        w = weights_array[i]
        result.append(f"a {u} {v} {w}\n")
        result.append(f"a {v} {u} {w}\n")

    return result