#include <iostream>
#include <map>
#include <memory>
#include <functional>
#include <chrono>

#include "kmeans.h"

// Number of times to run each method on each job
const int REPS = 100;

// Max n*k for running global k-means on a job
const int LIMIT = 75000;

/**
 * Describes a job to run REP times per seed method
 */
struct Job {
    std::string name;
    Data data;
    int k;
};

// Constructor helper for method list
template<class T>
std::unique_ptr<KMeans> make(const Data& d, int k) { return std::make_unique<T>(d, k); }

// List of method names and associated constructors
using Factory = std::function<std::unique_ptr<KMeans>(const Data&, int)>;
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
        jobs.push_back({"pen_digits", pen, 10});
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
    std::cout << "dataset,k,method,rep,sse,iters,ms\n";
    for (const auto &job : jobs) {
        for (const auto &[name, make] : METHODS) {
            auto km = make(job.data, job.k);
            for (int rep = 0; rep < REPS; rep++) {
                std::mt19937 run_rng(rep);
                auto t0 = std::chrono::steady_clock::now();
                Result r = km->run(run_rng);
                double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                std::cout << job.name << ',' << job.k << ',' << name << ',' << rep << ',' << r.sse << ',' << r.iterations << ',' << ms << '\n';
            }
        }
    }

    // Run global k-means once on each job small enough for it
    for (const auto &job : jobs) {
        if (job.data.n * job.k > LIMIT) continue;
        GlobalKMeans km(job.data, job.k);
        std::mt19937 run_rng(0);
        auto t0 = std::chrono::steady_clock::now();
        Result r = km.run(run_rng);
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        std::cout << job.name << ',' << job.k << ",global,0," << r.sse << ',' << r.iterations << ',' << ms << '\n';
    }

    return 0;
}
