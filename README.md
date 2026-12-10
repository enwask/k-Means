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

- `src/data.h`, `src/data.cpp`: `Data` type and dataset loaders/generators
- `src/kmeans.h`, `src/kmeans.cpp`: `KMeans` base class (with Lloyd's impl) and seeding subclasses
- `src/main.cpp`: entrypoint
