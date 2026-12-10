#include <iostream>
#include <map>

#include "kmeans.h"

/**
 * Describes a job to run some a number of times for all seed methods
 */
struct Job {
    std::string name;
    Data data;
    int k;
};

// Constructor helper for method list
template<class T>
std::unique_ptr<KMeans> make(const Data& d) { return std::make_unique<T>(d); }

// List of method names and associated constructors
using Factory = std::function<std::unique_ptr<KMeans>(const Data&)>;
const std::vector<std::pair<std::string, Factory>> METHODS{
    {"forgy", make<Forgy>},
    {"random_partition", make<RandomPartition>},
    {"farthest_first", make<FarthestFirst>},
    {"d_squared", make<DSquared>},
    {"greedy_d_squared", make<GreedyDSquared>}
};

int main(int argc, char** argv) {
    std::vector<Job> jobs;

    // Load Franti datasets
    for (std::string s : {"s1", "s2", "s3", "s4"}) {
        jobs.push_back({"franti_" + s, loadFranti("data/franti/" + s + ".txt"), 15});
    }

    // Load pen digits (split across two files)
    {
        Data pen = loadPenDigits("data/pendigits/pendigits.tra");
        Data tes = loadPenDigits("data/pendigits/pendigits.tes");
        pen.x.insert(pen.x.end(), tes.x.begin(), tes.x.end());
        pen.n += tes.n;
        jobs.push_back({"pen_digits", pen});
    }

    // Synthetic data
    std::mt19937 rng(998244353);
    for (double gap : {1, 2, 3, 4, 6, 8}) {
        for (int k : {5, 10, 20, 40}) {
            jobs.emplace_back("blobs_gap" + std::to_string(int(gap)) + "_k" + std::to_string(k),
                              makeBlobs(100 * k, 2, k, gap, rng),
                              k);
        }
    }

    // Do the runs
    // ...

    return 0;
}
