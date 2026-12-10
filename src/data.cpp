#include "data.h"

double* Data::point(int i) { return &x[i*d]; }
const double* Data::point(int i) const { return &x[i*d]; }

Data loadFranti(const std::string& path) {
    return {};
}

Data loadPenDigits(const std::string& path) {
    return {};
}

Data makeBlobs(int n, int d, int k, double gap, std::mt19937& rng) {
    return {};
}
