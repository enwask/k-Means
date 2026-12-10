#pragma once

#include <algorithm>
#include <cassert>
#include <random>
#include <ranges>
#include <vector>

#include "data.h"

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
    KMeans(const Data& data, int k) : data(data), k(k), centers{0, data.d, {}} {}
    virtual ~KMeans() = default;

    /**
     * Runs Lloyd's algorithm from the current centers.
     */
    Result lloyd() {
        std::vector<int> which_center(data.n, -1);
        std::vector<double> sums(k * data.d); // sum of points in each cluster
        std::vector<int> nums(k); // number of points in each cluster

        // Iterate until no assignment changes
        int num_iters = -1;
        while (true) {
            // Assign each point to its closest center
            bool any_changed = false; // whether anything changed this iteration
            for (int i = 0; i < data.n; i++) {
                // Iterate over all centers and check distance
                double old = (which_center[i] < 0) ? std::numeric_limits<double>::infinity()
                                                   : sqDistance(data.point(i), centers.point(which_center[i]), data.d);
                for (int j = 0; j < k; j++) {
                    double cur = sqDistance(data.point(i), centers.point(j), data.d);
                    if (cur < old) {
                        old = cur;
                        which_center[i] = j;
                        any_changed = true;
                    }
                }
            }

            // If no assignment changed, Lloyd's is done
            if (!any_changed) break;
            num_iters++;

            // Recompute centers as the mean of all points assigned to them
            std::fill(sums.begin(), sums.end(), 0.0);
            std::fill(nums.begin(), nums.end(), 0);
            for (int i = 0; i < data.n; i++) {
                const double *point = data.point(i);
                double *sum = &sums[which_center[i] * data.d];
                for (int t = 0; t < data.d; t++) sum[t] += point[t];
                nums[which_center[i]]++;
            }

            // Divide out the number of points to get the mean for each cluster
            for (int j = 0; j < k; j++) {
                if (nums[j] == 0) continue;
                double *center = centers.point(j);
                for (int t = 0; t < data.d; t++) center[t] = sums[j * data.d + t] / nums[j];
            }
        }

        // Compute the result SSE
        return Result{sse(), num_iters};
    }

    /**
     * Seeds centers according to this subclass's method, then runs Lloyd's.
     */
    Result run(std::mt19937& rng) {
        centers.n = k;
        centers.x.assign(k * data.d, 0.0);

        seed(rng);
        return lloyd();
    }

    /**
     * Retrieves the current (may be seeded or final) centers.
     */
    const Data& getCenters() const {
        return centers;
    }

protected:
    /**
     * Seeds the initial k centers before running Lloyd's.
     * Implemented by subclasses.
     */
    virtual void seed(std::mt19937& rng) = 0;

    /**
     * SSE of the data against the current centers.
     */
    double sse() const {
        double s = 0;
        for (int i = 0; i < data.n; i++) {
            double best = sqDistance(data.point(i), centers.point(0), data.d);
            for (int j = 1; j < k; j++) {
                best = std::min(best, sqDistance(data.point(i), centers.point(j), data.d));
            }
            s += best;
        }
        return s;
    }

    const Data& data;
    int k = 0;
    Data centers;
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
    void seed(std::mt19937& rng) override {
        assert(k <= data.n);
        std::vector<int> indices(k);

        // Sample k distinct indices from [0, n)
        auto view = std::views::iota(0, data.n);
        std::sample(view.begin(), view.end(), indices.begin(), k, rng);

        // Set each center to the point it was assigned
        for (int j = 0; j < k; j++) {
            std::copy_n(data.point(indices[j]), data.d, centers.point(j));
        }
    }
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
    void seed(std::mt19937& rng) override {
        // Distribution for assigning clusters to points
        std::uniform_int_distribution<int> cluster_dist(0, k - 1);

        // Zero-fill the centers and initialize a count assigned to each cluster, for means later
        std::fill(centers.x.begin(), centers.x.end(), 0.0);
        std::vector<int> nums(k, 0);

        // Choose a cluster for each point and accumulate it into that cluster's mean
        for (int i = 0; i < data.n; i++) {
            int j = cluster_dist(rng);
            nums[j]++;

            const double *point = data.point(i);
            double *center = centers.point(j);
            for (int d = 0; d < data.d; d++) center[d] += point[d];
        }

        // Divide out counts to get the means
        for (int j = 0; j < k; j++) {
            if (nums[j] == 0) continue;
            double *center = centers.point(j);
            for (int d = 0; d < data.d; d++) center[d] /= nums[j];
        }
    }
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
    void seed(std::mt19937& rng) override {
        assert(k <= data.n);

        // Choose the first center at random from the input data
        int i_c1 = std::uniform_int_distribution<int>(0, data.n - 1)(rng);
        std::copy_n(data.point(i_c1), data.d, centers.point(0));

        // D(x)^2 = squared distance from a point to its closest center among those already chosen
        std::vector<double> D2(data.n);
        for (int i = 0; i < data.n; i++) {
            D2[i] = sqDistance(data.point(i), centers.point(0), data.d);
        }

        // Iteratively choose the next center, picking the point furthest away from any center already chosen
        for (int j = 1; j < k; j++) {
            int i_cj = 0;
            for (int i = 1; i < data.n; i++) {
                if (D2[i] > D2[i_cj]) i_cj = i;
            }

            std::copy_n(data.point(i_cj), data.d, centers.point(j));

            // Update D2 to account for the new center
            for (int i = 0; i < data.n; i++) {
                D2[i] = std::min(D2[i], sqDistance(data.point(i), centers.point(j), data.d));
            }
        }
    }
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
class DSquared : public KMeans {
public:
    using KMeans::KMeans;

protected:
    void seed(std::mt19937& rng) override {
        // Choose the first center at random from the input data
        int i_c1 = std::uniform_int_distribution<int>(0, data.n - 1)(rng);
        std::copy_n(data.point(i_c1), data.d, centers.point(0));

        // D(x)^2 = squared distance from a point to its closest center among those already chosen
        std::vector<double> D2(data.n);
        for (int i = 0; i < data.n; i++) {
            D2[i] = sqDistance(data.point(i), centers.point(0), data.d);
        }

        // Iteratively choose the next center with probability proportional to D(x)^2
        for (int j = 1; j < k; j++) {
            std::discrete_distribution<int> dist(D2.begin(), D2.end());
            int w = dist(rng);
            std::copy_n(data.point(w), data.d, centers.point(j));

            for (int i = 0; i < data.n; i++) {
                D2[i] = std::min(D2[i], sqDistance(data.point(i), centers.point(j), data.d));
            }
        }
    }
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
class GreedyDSquared : public KMeans {
public:
    using KMeans::KMeans;

protected:
    void seed(std::mt19937& rng) override {
        // Choose the first center at random from the input data
        int i_c1 = std::uniform_int_distribution<int>(0, data.n - 1)(rng);
        std::copy_n(data.point(i_c1), data.d, centers.point(0));

        int num_candidates = 2 + floor(log(k));

        // D(x)^2 = squared distance from a point to its closest center among those already chosen
        std::vector<double> D2(data.n);
        for (int i = 0; i < data.n; i++) {
            D2[i] = sqDistance(data.point(i), centers.point(0), data.d);
        }

        // Iteratively choose the next center by choosing num_candidates candidates for the center and picking the one that minimizes SSE
        for (int j = 1; j < k; j++) {
            // Choose candidates for c_j
            std::vector<int> indices(num_candidates);
            std::discrete_distribution<int> dist(D2.begin(), D2.end());
            std::generate(indices.begin(), indices.end(), [&] { return dist(rng); });

            // Calculate sse if idx is chosen as a center
            auto sse = [&](int idx) -> double {
                double s = 0;
                for (int i = 0; i < data.n; i++) {
                    s += std::min(D2[i], sqDistance(data.point(i), data.point(idx), data.d));
                }
                return s;
            };

            // Pick candidate that minimizes sse
            int i_cj = -1;
            double best_sse = std::numeric_limits<double>::infinity();
            for (int i : indices) {
                double this_sse = sse(i);
                if (this_sse < best_sse) {
                    best_sse = this_sse;
                    i_cj = i;
                }
            }

            std::copy_n(data.point(i_cj), data.d, centers.point(j));

            // Update D2 to account for the new center
            for (int i = 0; i < data.n; i++) {
                D2[i] = std::min(D2[i], sqDistance(data.point(i), centers.point(j), data.d));
            }
        }
    }
};

/**
 * Given centers (helper for Global k-means).
 *
 * Initialize centers to the first k centers of a given set of centers
 */
class GivenCenters : public KMeans {
public:
    using KMeans::KMeans;

    GivenCenters(const Data& data, int k, const Data& given) : KMeans(data, k) {
        assert(given.n >= k);
        centers.n = k;
        centers.x.assign(given.x.begin(), given.x.begin() + k * data.d);
    }

protected:
    void seed(std::mt19937& rng) override {}
};


/**
 * Global k-means (reference).
 *
 * Choose the first center c_1 to be the mean of the input data. For each i in
 * [2, k], try every data point x as a candidate for c_i: run Lloyd's algorithm
 * until convergence with centers {c_1, ..., c_{i-1}, x}, and keep the converged
 * centers from the run with the lowest SSE a the starting centers for the next 
 * iteration. 
 * 
 * This requires n full runs of Lloyd's for each of the k centers, so it's far 
 * too expensive to be a practical seeding method. We run it once per dataset and 
 * use its result as the reference SSE value.
 */
class GlobalKMeans : public KMeans {
public:
    using KMeans::KMeans;

protected:
    void seed(std::mt19937& rng) override {
        // Choose first center to be mean of the input data
        double *c1 = centers.point(0);
        std::fill_n(c1, data.d, 0.0);
        for (int i = 0; i < data.n; i++) {
            const double *point = data.point(i);
            for (int t = 0; t < data.d; t++) c1[t] += point[t];
        }
        for (int t = 0; t < data.d; t++) c1[t] /= data.n;

        // Iteratively choose the next center by trying every data point as a candidate
        for (int j = 1; j < k; j++) {
            double best_sse = std::numeric_limits<double>::infinity();
            std::vector<double> best_centers;

            for (int i = 0; i < data.n; i++) {
                // Run Lloyd's with centers {c_0, ..., c_{j-1}, x_i}
                std::copy_n(data.point(i), data.d, centers.point(j));
                GivenCenters this_kmeans(data, j + 1, centers);
                double this_sse = this_kmeans.lloyd().sse;

                if (this_sse < best_sse) {
                    best_sse = this_sse;
                    best_centers = this_kmeans.getCenters().x;
                }
            }

            // Keep the converged centers from the best run
            std::copy(best_centers.begin(), best_centers.end(), centers.x.begin());
        }
    }
};
