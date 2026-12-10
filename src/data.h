#pragma once

#include <algorithm>
#include <cassert>
#include <cmath>
#include <fstream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

/**
 * Describes a set of n points in R^d.
 * Points are stored as a flat vector; point i has components x[i*d], ..., x[i*d+d-1].
 */
struct Data {
    int n, d;
    std::vector<double> x;

    double* point(int i) { return &x[i*d]; }
    const double* point(int i) const { return &x[i*d]; }
};

/**
 * Squared distance between two points in R^d
 */
inline double sqDistance(const double* a, const double* b, int d) {
    double res = 0;
    for (int i = 0; i < d; i++) {
        double diff = a[i] - b[i];
        res += diff * diff;
    }
    return res;
}

/**
 * Euclidean distance between two points in R^d
 */
inline double distance(const double* a, const double* b, int d) {
    return std::sqrt(sqDistance(a, b, d));
}

/**
 * Loads a data file from Franti's datasets (5000 2D points in 15 clusters,
 * with varying overlap between the clusters).
 *
 * Each line is one point with two space-separated components.
 */
inline Data loadFranti(const std::string& path) {
    std::ifstream fin(path);
    if (!fin) throw std::runtime_error("could not open " + path);

    // Read pairs of coordinates until the end of the file
    Data data{0, 2, {}};
    double a, b;
    while (fin >> a >> b) {
        data.x.push_back(a);
        data.x.push_back(b);
        data.n++;
    }
    return data;
}

/**
 * Loads the UCI Pen-Based Recognition of Handwritten Digits dataset.
 *
 * Each point is a handwritten digit as 8 rescaled (x,y) pen positions, giving
 * 16 components for each data point.
 *
 * Each line is a comma-separated list of components followed by the digit
 * label (we drop this label for our purposes).
 */
inline Data loadPenDigits(const std::string& path) {
    std::ifstream fin(path);
    if (!fin) throw std::runtime_error("could not open " + path);

    // Each line is 16 components and a label, separated by commas
    Data data{0, 16, {}};
    double v;
    char comma;
    while (fin >> v) {
        data.x.push_back(v);
        for (int t = 1; t < 16; t++) {
            fin >> comma >> v;
            data.x.push_back(v);
        }

        // Skip the trailing label
        int label;
        fin >> comma >> label;
        assert(fin);
        data.n++;
    }
    return data;
}

/**
 * Generates n synthetic points in R^d from k isotropic Gaussian distributions
 * with unit variance.
 *
 * `gap` is the distance between cluster centers.
 * `true_centers` gets the k cluster centers.
 */
inline Data makeBlobs(int n, int d, int k, double gap, std::mt19937& rng, Data& true_centers) {
    std::uniform_real_distribution<double> unif(0.0, 1.0);
    std::normal_distribution<double> norm(0.0, 1.0);

    // Choose random cluster centers in [0,1]^d
    Data mu{k, d, std::vector<double>(k * d)};
    for (double &x : mu.x) x = unif(rng);

    // Rescale so the minimum distance between a pair of centers equals gap
    double min_dist = std::numeric_limits<double>::infinity();
    for (int i = 0; i < k; i++) {
        for (int j = i+1; j < k; j++) {
            min_dist = std::min(min_dist, distance(mu.point(i), mu.point(j), d));
        }
    }
    for (double &x : mu.x) x *= gap / min_dist;

    // Copy over the true centers
    true_centers = mu;

    // Assign each point i to cluster i%k, sampling from a normal distribution with that mean
    Data res{n, d, std::vector<double>(n * d)};
    for (int i = 0; i < n; i++) {
        int j = i % k;
        for (int l = 0; l < d; l++) {
            res.point(i)[l] = mu.point(j)[l] + norm(rng);
        }
    }
    return res;
}
