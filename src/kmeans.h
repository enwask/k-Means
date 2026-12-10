#pragma once

#include <random>
#include <vector>

#include "data.h"

/**
 * Describes the chosen, current or converged centers for clusters.
 *
 * Center i has components c[i*d], ..., c[i*d+d-1].
 */
using Centers = std::vector<double>;

/**
 * Describes the result of a Lloyd's run with final SSE and iteration count.
 */
struct Result {
    double sse;
    int iterations;
};

/**
 * Class that runs k-means clustering on a given dataset.
 *
 * The base class implements Lloyd's algorithm.
 * Subclasses implement `seed` with various different seeding methods.
 */
class KMeans {
public:
    explicit KMeans(const Data& data) : data(data) {}
    virtual ~KMeans() = default;

    /**
     * Run's Lloyd's algorithm from the current centers.
     */
    Result lloyd() {
        return {};
    }

    /**
     * Seeds centers according to this subclass's method, then runs Lloyd's.
     */
    Result run(int k, std::mt19937& rng) {
        this->k = k;
        seed(rng);
        return lloyd();
    }

    /**
     * Retrieves the current (may seeded or final) centers.
     */
    const Centers& getCenters() const {
        return centers;
    }

protected:
    /**
     * Seeds the initial k centers before running Lloyd's.
     * Implemented by subclasses.
     */
    virtual void seed(std::mt19937& rng) = 0;

    const Data& data;
    int k = 0;
    Centers centers;
};

/**
 * Random points (Forgy).
 *
 * Choose k distinct data points uniformly at random from the input data set;
 * this is exactly the set of initial centers. Takes O(kd) time, and serves as
 * a standard baseline. It does not take into account any geometry of the input
 * data, so it often places multiple centers in the same cluster while leaving
 * other clusters without any centers.
 */
class Forgy : public KMeans {
public:
    using KMeans::KMeans;

protected:
    void seed(std::mt19937& rng) override {}
};

/**
 * Random partition.
 *
 * Form a random partition of the input data by assigning a random cluster
 * uniformly from [1, k] to each point. Then define the i-th center as the mean
 * of all points assigned to the i-th cluster. Takes O(nd) time. The chosen
 * centers are all close to the global data mean, so Lloyd's algorithm must
 * spend many iterations untangling these initial clusters.
 */
class RandomPartition : public KMeans {
public:
    using KMeans::KMeans;

protected:
    void seed(std::mt19937& rng) override {}
};

/**
 * Farthest-first.
 *
 * Choose the first center c_1 uniformly at random from the input data. Then,
 * for each i in [2, k], set c_i to the point farthest from any center chosen
 * so far (the x maximizing D(x)). Takes O(nkd) time. It spreads our chosen
 * centers across the data, but a single outlier will always be the farthest
 * point, so it is always chosen as a center.
 */
class FarthestFirst : public KMeans {
public:
    using KMeans::KMeans;

protected:
    void seed(std::mt19937& rng) override {}
};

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
class KMeansPP : public KMeans {
public:
    using KMeans::KMeans;

protected:
    void seed(std::mt19937& rng) override {}
};

/**
 * Greedy D^2 seeding.
 *
 * Choose the first center c_1 uniformly at random from the input data. Then,
 * for each i in [2, k], choose l candidates for c_i using the same probability
 * distribution as D^2 seeding, and keep the candidate that minimizes SSE over
 * all centers chosen so far. Takes O(nkdl) time. We use l = 2 + floor(ln k)
 * candidates (the scikit-learn default).
 */
class GreedyKMeansPP : public KMeans {
public:
    using KMeans::KMeans;

protected:
    void seed(std::mt19937& rng) override {}
};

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
class GlobalKMeans : public KMeans {
public:
    using KMeans::KMeans;

protected:
    void seed(std::mt19937& rng) override {}
};
