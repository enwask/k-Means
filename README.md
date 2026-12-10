# MAP 4112 Final Project

Compares seeding methods for k-means clustering (Forgy, random partition, farthest-first, k-means++, greedy k-means++) against a global k-means reference, measuring convergence rate and final sum of squared errors (SSE) from Lloyd's algorithm.

## Build

Requires a C++17 compiler and `make`.

```sh
make
```

## Run

```sh
./kmeans
```

## Clean

```sh
make clean
```

## Layout

- `src/data.h`: `Data` type and dataset loaders/generators
- `src/kmeans.h`: `KMeans` base class (with Lloyd's impl) and seeding subclasses
- `src/main.cpp`: entrypoint

## Data

- `data/franti/`: Fränti S-sets S1–S4 (`s?.txt`, 5000 2D points each), with actual centroids (`s?-cb.txt`) and labels (`s?-label.pa`). Source: https://cs.uef.fi/sipu/datasets/. P. Fränti and O. Virmajoki, "Iterative shrinking method for clustering problems", Pattern Recognition 39(5), 2006 (no license; the site asks for citation).
- `data/pendigits/`: UCI Pen-Based Recognition of Handwritten Digits (`pendigits.tra`, `pendigits.tes`). Source: https://archive.ics.uci.edu/dataset/81. E. Alpaydin and F. Alimoglu, Pen-Based Recognition of Handwritten Digits, UCI Machine Learning Repository, 1996, doi:10.24432/C5MG6K (CC BY 4.0).
