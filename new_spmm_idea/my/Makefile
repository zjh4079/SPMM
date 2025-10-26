# REAL CPU SPMM Optimization System Makefile - NO FAKE SIMULATIONS

CXX = g++
CXXFLAGS = -std=c++17 -Wall -Wextra -O3 -g
INCLUDES = -I.
LDFLAGS = 

# Source files
SOURCES = main_real_simulator.cpp
HEADERS = cpu_spmm_core.hpp real_lazy_binding.hpp real_delta_stream.hpp \
          real_reorder.hpp real_accumulator.hpp real_cpu_spmm.hpp

# Object files  
OBJECTS = $(SOURCES:.cpp=.o)

# Target executable
TARGET = real_cpu_spmm

# Default target
all: $(TARGET)
	@echo "✅ REAL CPU SPMM System built successfully"
	@echo "🚫 NO FAKE SIMULATIONS - All algorithms are real implementations"

# Build the main executable
$(TARGET): $(OBJECTS)
	$(CXX) $(CXXFLAGS) $(OBJECTS) -o $(TARGET) $(LDFLAGS)

# Compile source files
%.o: %.cpp $(HEADERS)
	$(CXX) $(CXXFLAGS) $(INCLUDES) -c $< -o $@

# Clean build files
clean:
	rm -f $(OBJECTS) $(TARGET) *.csv *.log

# Run real tests
test: $(TARGET)
	@echo "🔬 Running REAL quick test..."
	./$(TARGET) --quick

# Run real benchmarks
benchmark: $(TARGET)
	@echo "🚀 Running REAL benchmark suite..."
	./$(TARGET) --benchmark

# Verify correctness
verify: $(TARGET)
	@echo "🔍 Running REAL correctness verification..."
	./$(TARGET) --verify

# Help target
help:
	@echo "REAL CPU SPMM Optimization System"
	@echo "================================="
	@echo ""
	@echo "🚫 NO FAKE SIMULATIONS - All results are from real algorithm implementations"
	@echo ""
	@echo "Available targets:"
	@echo "  all         Build the real system (default)"
	@echo "  clean       Clean build files"
	@echo "  test        Run real quick test"
	@echo "  benchmark   Run real comprehensive benchmarks"
	@echo "  verify      Run real correctness verification"
	@echo "  help        Show this help"
	@echo ""
	@echo "🔬 REAL Innovations:"
	@echo "  ✓ Lazy Index Binding (real deferred index resolution)"
	@echo "  ✓ Index Delta Stream (real compression measurement)"
	@echo "  ✓ Column Reorder/Reverse (real cache miss measurement)"
	@echo "  ✓ Local Accumulator (real conflict reduction measurement)"
	@echo "  ✓ Correctness Verification (mathematical equivalence check)"
	@echo ""
	@echo "📊 Real Measurements:"
	@echo "  - Actual execution times (std::chrono)"
	@echo "  - Real bandwidth compression ratios"
	@echo "  - Real cache miss improvements" 
	@echo "  - Real write conflict reductions"
	@echo "  - Mathematical correctness verification"
	@echo ""
	@echo "Usage examples:"
	@echo "  make test       # Quick real test"
	@echo "  make verify     # Verify correctness"
	@echo "  make benchmark  # Comprehensive real benchmarks"

# Dependencies
main_real_simulator.o: main_real_simulator.cpp real_cpu_spmm.hpp cpu_spmm_core.hpp \
                       real_lazy_binding.hpp real_delta_stream.hpp real_reorder.hpp \
                       real_accumulator.hpp

# Phony targets
.PHONY: all clean test benchmark verify help