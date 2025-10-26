# SpArch Simulator Makefile

CXX = g++
CXXFLAGS = -std=c++17 -Wall -Wextra -O3 -g
INCLUDES = -I.
LDFLAGS = 

# Source files
SOURCES = main_simulator.cpp sparse_matrix.cpp
HEADERS = sparch_simulator.hpp comparator_array.hpp merge_tree.hpp matrix_condensing.hpp \
          huffman_scheduler.hpp row_prefetcher.hpp sparch_system.hpp

# Object files
OBJECTS = $(SOURCES:.cpp=.o)

# Target executable
TARGET = sparch_simulator

# Default target
all: $(TARGET)

# Build the main executable
$(TARGET): $(OBJECTS)
	$(CXX) $(CXXFLAGS) $(OBJECTS) -o $(TARGET) $(LDFLAGS)

# Compile source files
%.o: %.cpp $(HEADERS)
	$(CXX) $(CXXFLAGS) $(INCLUDES) -c $< -o $@

# Clean build files
clean:
	rm -f $(OBJECTS) $(TARGET) *.csv *.log

# Run tests
test: $(TARGET)
	./$(TARGET) --quick

# Run benchmarks
benchmark: $(TARGET)
	./$(TARGET) --benchmark

# Generate test matrices
generate_test_matrices:
	@echo "32 32" > test_matrix_a.txt
	@echo "0 0 1.5" >> test_matrix_a.txt
	@echo "0 2 2.3" >> test_matrix_a.txt
	@echo "1 1 3.1" >> test_matrix_a.txt
	@echo "2 0 -1.2" >> test_matrix_a.txt
	@echo "2 2 4.7" >> test_matrix_a.txt
	@echo ""
	@echo "32 32" > test_matrix_b.txt
	@echo "0 1 0.8" >> test_matrix_b.txt
	@echo "1 0 1.2" >> test_matrix_b.txt
	@echo "1 2 2.4" >> test_matrix_b.txt
	@echo "2 0 -0.5" >> test_matrix_b.txt
	@echo "2 2 3.6" >> test_matrix_b.txt
	@echo "Generated test_matrix_a.txt and test_matrix_b.txt"

# Test with generated matrices
test_files: $(TARGET) generate_test_matrices
	./$(TARGET) --file test_matrix_a.txt test_matrix_b.txt

# Help target
help:
	@echo "SpArch Simulator Build System"
	@echo ""
	@echo "Available targets:"
	@echo "  all                 Build the simulator (default)"
	@echo "  clean               Clean build files"
	@echo "  test                Run quick test"
	@echo "  benchmark           Run full benchmark suite"
	@echo "  generate_test_matrices  Create sample matrix files"
	@echo "  test_files          Test with sample matrix files"
	@echo "  help                Show this help message"
	@echo ""
	@echo "Usage examples:"
	@echo "  make                          # Build simulator"
	@echo "  make test                     # Quick test"
	@echo "  make benchmark                # Full benchmarks"
	@echo "  ./sparch_simulator --help     # Show simulator options"

# Dependencies
main_simulator.o: main_simulator.cpp sparch_system.hpp sparch_simulator.hpp \
                  comparator_array.hpp merge_tree.hpp matrix_condensing.hpp \
                  huffman_scheduler.hpp row_prefetcher.hpp

sparse_matrix.o: sparse_matrix.cpp sparch_simulator.hpp

# Phony targets
.PHONY: all clean test benchmark generate_test_matrices test_files help
