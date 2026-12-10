CXX ?= c++
CXXFLAGS ?= -std=c++20 -O2 -Wall -Wextra

SRC := $(wildcard src/*.cpp)
OBJ := $(SRC:src/%.cpp=build/%.o)
HDR := $(wildcard src/*.h)

kmeans: $(OBJ)
	$(CXX) $(CXXFLAGS) -o $@ $^

build/%.o: src/%.cpp $(HDR) | build
	$(CXX) $(CXXFLAGS) -c -o $@ $<

build:
	mkdir -p build

clean:
	rm -rf build kmeans

.PHONY: clean
