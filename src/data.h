#pragma once

#include <cmath>
#include <random>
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
    return {};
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
    return {};
}

/**
 * Generates n synthetic points in R^d from k isotropic Gaussian distributions
 * with unit variance.
 *
 * `gap` is the distance between cluster centers.
 */
inline Data makeBlobs(int n, int d, int k, double gap, std::mt19937& rng) {
    return {};
}
