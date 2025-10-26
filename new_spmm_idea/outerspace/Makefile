# OuterSPACE Simulator Makefile

CXX = g++
CXXFLAGS = -std=c++17 -Wall -Wextra -O3 -g
INCLUDES = -I.
LDFLAGS = 

# Source files
SOURCES = main_simulator.cpp
HEADERS = outerspace_simulator.hpp processing_element.hpp reconfigurable_cache.hpp \
          processing_tile.hpp outer_product_algorithm.hpp outerspace_system.hpp

# Object files
OBJECTS = $(SOURCES:.cpp=.o)

# Target executable
TARGET = outerspace_simulator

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

# Run R-MAT benchmarks
rmat: $(TARGET)
	./$(TARGET) --rmat

# Generate test matrices
generate_test_matrices:
	@echo "64 64" > test_matrix.txt
	@echo "0 0 1.5" >> test_matrix.txt
	@echo "0 2 2.3" >> test_matrix.txt
	@echo "1 1 3.1" >> test_matrix.txt
	@echo "2 0 -1.2" >> test_matrix.txt
	@echo "2 2 4.7" >> test_matrix.txt
	@echo "5 10 0.8" >> test_matrix.txt
	@echo "10 5 1.9" >> test_matrix.txt
	@echo "15 20 -2.1" >> test_matrix.txt
	@echo "Generated test_matrix.txt"

# Test with generated matrix
test_file: $(TARGET) generate_test_matrices
	./$(TARGET) --file test_matrix.txt

# Help target
help:
	@echo "OuterSPACE Simulator Build System"
	@echo ""
	@echo "Available targets:"
	@echo "  all                 Build the simulator (default)"
	@echo "  clean               Clean build files"
	@echo "  test                Run quick test"
	@echo "  benchmark           Run full benchmark suite"
	@echo "  rmat                Run R-MAT benchmarks"
	@echo "  generate_test_matrices  Create sample matrix file"
	@echo "  test_file           Test with sample matrix file"
	@echo "  help                Show this help message"
	@echo ""
	@echo "Usage examples:"
	@echo "  make                          # Build simulator"
	@echo "  make test                     # Quick test"
	@echo "  make benchmark                # Full benchmarks"
	@echo "  make rmat                     # R-MAT power-law graphs"
	@echo "  ./outerspace_simulator --help # Show simulator options"

# Dependencies
main_simulator.o: main_simulator.cpp outerspace_system.hpp outerspace_simulator.hpp \
                  processing_element.hpp reconfigurable_cache.hpp processing_tile.hpp \
                  outer_product_algorithm.hpp

# Phony targets
.PHONY: all clean test benchmark rmat generate_test_matrices test_file help
