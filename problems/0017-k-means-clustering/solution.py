def k_means_clustering(points: list[tuple[float, ...]], k: int, initial_centroids: list[tuple[float, ...]], max_iterations: int) -> list[tuple[float, ...]]:
    # Your code here
    centroids = [tuple(c) for c in initial_centroids]
    dim = len(centroids[0])

    for _ in range(max_iterations):
        clusters = [[] for _ in range(k)]

        for p in points:
            best_i = 0
            best_dist = float("inf")
            for i, c in enumerate(centroids):
                dist = sum((p[d] - c[d]) ** 2 for d in range(dim))
                if dist < best_dist:
                    best_dist = dist
                    best_i = i
            clusters[best_i].append(p)

        new_centroids = []
        for i in range(k):
            if clusters[i]:
                mean = tuple(
                    sum(p[d] for p in clusters[i]) / len(clusters[i])
                    for d in range(dim)
                )
                new_centroids.append(mean)
            else:
                new_centroids.append(centroids[i])
        
        converged = True
        for i in range(k):
            for d in range(dim):
                if abs(new_centroids[i][d] - centroids[i][d]) > 1e-12:
                    converged = False
                    break
            if not converged:
                break

        centroids = new_centroids
        if converged:
            break


    final_centroids = [tuple(round(v, 4) for v in c) for c in centroids]
    return final_centroids