#include "kmeans.h"

KMeans::KMeans(const Data& data) : data(data) {}

Result KMeans::lloyd() {
    return {};
}

Result KMeans::run(int k, std::mt19937& rng) {
    this->k = k;
    seed(rng);
    return lloyd();
}

const Centers& KMeans::getCenters() const {
    return centers;
}

/**
 * Random points (Forgy).
 *
 * Choose k distinct data points uniformly at random from the input data set;
 * this is exactly the set of initial centers. Takes O(kd) time, and serves as
 * a standard baseline. It does not take into account any geometry of the input
 * data, so it often places multiple centers in the same cluster while leaving
 * other clusters without any centers.
 */
void Forgy::seed(std::mt19937& rng) {}

/**
 * Random partition.
 *
 * Form a random partition of the input data by assigning a random cluster
 * uniformly from [1, k] to each point. Then define the i-th center as the mean
 * of all points assigned to the i-th cluster. Takes O(nd) time. The chosen
 * centers are all close to the global data mean, so Lloyd's algorithm must
 * spend many iterations untangling these initial clusters.
 */
void RandomPartition::seed(std::mt19937& rng) {}

/**
 * Farthest-first.
 *
 * Choose the first center c_1 uniformly at random from the input data. Then,
 * for each i in [2, k], set c_i to the point farthest from any center chosen
 * so far (the x maximizing D(x)). Takes O(nkd) time. It spreads our chosen
 * centers across the data, but a single outlier will always be the farthest
 * point, so it is always chosen as a center.
 */
void FarthestFirst::seed(std::mt19937& rng) {}

/**
 * D^2 seeding (k-means++).
 *
 * Choose the first center c_1 uniformly at random from the input data. Then,
 * for each i in [2, k], choose the next center c_i = x randomly with
 * probability D(x)^2 / sum_y D(y)^2. Points far away from already-chosen
 * centers are much more likely to be chosen, but not certain, which spreads
 * out the centers without getting stuck on singular outliers. Takes O(nkd)
 * time, and gives E[SSE] <= 8(ln k + 2) SSE_optimal before even running
 * Lloyd's algorithm.
 */
void KMeansPP::seed(std::mt19937& rng) {}

/**
 * Greedy D^2 seeding.
 *
 * Choose the first center c_1 uniformly at random from the input data. Then,
 * for each i in [2, k], choose l candidates for c_i using the same probability
 * distribution as D^2 seeding, and keep the candidate that minimizes SSE over
 * all centers chosen so far. Takes O(nkdl) time. We use l = 2 + floor(ln k)
 * candidates (the scikit-learn default).
 */
void GreedyKMeansPP::seed(std::mt19937& rng) {}

/**
 * Global k-means (reference).
 *
 * Choose the first center c_1 to be the mean of the input data. For each i in
 * [2, k], try every data point x as a candidate for c_i: run Lloyd's algorithm
 * until convergence with centers {c_1, ..., c_{i-1}, x}, and keep the choice
 * of c_i that minimizes SSE. This requires n full runs of Lloyd's for each of
 * the k centers, so it's far too expensive to be a practical seeding method.
 * We run it once per dataset and use its result as the reference SSE value.
 */
void GlobalKMeans::seed(std::mt19937& rng) {}
