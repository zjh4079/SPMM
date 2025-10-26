#include "outerspace_system.hpp"
#include <iostream>
#include <fstream>
#include <random>
#include <chrono>
#include <iomanip>
#include <cstdint>
#include <memory>
#include <algorithm>

// Matrix generator for testing
class OuterSpaceMatrixGenerator {
public:
    static std::vector<SparseElement> generate_random_matrix(uint32_t rows, uint32_t cols, double density, 
                                                            unsigned seed = 42) {
        std::vector<SparseElement> elements;
        std::mt19937 gen(seed);
        std::uniform_real_distribution<double> value_dist(-10.0, 10.0);
        std::uniform_real_distribution<double> density_dist(0.0, 1.0);
        
        for (uint32_t row = 0; row < rows; row++) {
            for (uint32_t col = 0; col < cols; col++) {
                if (density_dist(gen) < density) {
                    double value = value_dist(gen);
                    if (value != 0.0) {
                        elements.emplace_back(row, col, value);
                    }
                }
            }
        }
        
        std::sort(elements.begin(), elements.end());
        return elements;
    }
    
    static std::vector<SparseElement> generate_rmat_matrix(uint32_t vertices, uint32_t edges,
                                                          double a = 0.57, double b = 0.19, double c = 0.19) {
        std::vector<SparseElement> elements;
        std::mt19937 gen(42);
        
        // Generate R-MAT graph as adjacency matrix
        for (uint32_t e = 0; e < edges; e++) {
            uint32_t u = 0, v = 0;
            uint32_t n = vertices;
            
            // R-MAT generation algorithm
            while (n > 1) {
                n = n / 2;
                std::uniform_real_distribution<double> dist(0.0, 1.0);
                double prob = dist(gen);
                
                if (prob < a) {
                    // Quadrant A: (u, v)
                } else if (prob < a + b) {
                    // Quadrant B: (u, v + n)
                    v += n;
                } else if (prob < a + b + c) {
                    // Quadrant C: (u + n, v)
                    u += n;
                } else {
                    // Quadrant D: (u + n, v + n)
                    u += n;
                    v += n;
                }
            }
            
            if (u < vertices && v < vertices && u != v) {
                elements.emplace_back(u, v, 1.0);
                // Add symmetric edge for undirected graph
                elements.emplace_back(v, u, 1.0);
            }
        }
        
        // Remove duplicates
        std::sort(elements.begin(), elements.end());
        elements.erase(std::unique(elements.begin(), elements.end(), 
                                  [](const SparseElement& a, const SparseElement& b) {
                                      return a.row == b.row && a.col == b.col;
                                  }), elements.end());
        
        return elements;
    }
    
    static std::vector<SparseElement> load_matrix_from_file(const std::string& filename) {
        std::vector<SparseElement> elements;
        std::ifstream file(filename);
        
        if (!file.is_open()) {
            std::cerr << "Error: Cannot open file " << filename << std::endl;
            return elements;
        }
        
        uint32_t rows, cols;
        file >> rows >> cols;
        
        uint32_t row, col;
        double value;
        while (file >> row >> col >> value) {
            elements.emplace_back(row, col, value);
        }
        
        std::sort(elements.begin(), elements.end());
        return elements;
    }
};

// BenchmarkResult structure (moved to global scope for helper access)
struct BenchmarkResult {
        std::string name;
        uint32_t matrix_size;
        double density;
        size_t nnz;
        uint64_t cycles;
        uint64_t multiply_ops;
        uint64_t merge_ops;
        uint64_t hbm_accesses;
        double pe_utilization;
        double l0_hit_rate;
        double l1_hit_rate;
        double bandwidth_utilization;
        
        void print() const {
            std::cout << "Benchmark: " << name << std::endl;
            std::cout << "  Matrix: " << matrix_size << "×" << matrix_size << std::endl;
            std::cout << "  Density: " << std::fixed << std::setprecision(4) << density * 100.0 << "%" << std::endl;
            std::cout << "  Non-zeros: " << nnz << std::endl;
            std::cout << "  Cycles: " << cycles << std::endl;
            std::cout << "  Multiply Operations: " << multiply_ops << std::endl;
            std::cout << "  Merge Operations: " << merge_ops << std::endl;
            std::cout << "  HBM Accesses: " << hbm_accesses << std::endl;
            std::cout << "  PE Utilization: " << std::fixed << std::setprecision(2) << pe_utilization << "%" << std::endl;
            std::cout << "  L0 Hit Rate: " << std::fixed << std::setprecision(2) << l0_hit_rate << "%" << std::endl;
            std::cout << "  L1 Hit Rate: " << std::fixed << std::setprecision(2) << l1_hit_rate << "%" << std::endl;
            std::cout << "  Bandwidth Utilization: " << std::fixed << std::setprecision(2) << bandwidth_utilization << "%" << std::endl;
            
            if (cycles > 0) {
                // **FIX**: Correct GFLOPS calculation (operations per second in billions)
                double ops_per_second = (double)(multiply_ops + merge_ops) / cycles * OuterSpaceConfig::PE_CLOCK_FREQ_GHZ * 1e9;
                double gflops = ops_per_second / 1e9; // Convert to GFLOPS
                
                std::cout << "  Performance: " << std::fixed << std::setprecision(3) << gflops << " GFLOPS" << std::endl;
                
                double ops_per_cycle = (double)(multiply_ops + merge_ops) / cycles;
                std::cout << "  Compute Efficiency: " << std::fixed << std::setprecision(3) << ops_per_cycle << " ops/cycle" << std::endl;
                
                // **FIX**: Add detailed performance breakdown
                if (multiply_ops > 0) {
                    std::cout << "  Multiply Efficiency: " << std::fixed << std::setprecision(3) 
                              << (double)multiply_ops / cycles << " multiply-ops/cycle" << std::endl;
                }
                if (merge_ops > 0) {
                    std::cout << "  Merge Efficiency: " << std::fixed << std::setprecision(3) 
                              << (double)merge_ops / cycles << " merge-ops/cycle" << std::endl;
                }
            }
            std::cout << std::endl;
        }
};

// Benchmark suite for OuterSPACE
class OuterSpaceBenchmark {
private:
    std::vector<BenchmarkResult> results;
    
public:
    void run_synthetic_benchmarks() {
        std::cout << "=== Running OuterSPACE Synthetic Benchmarks ===" << std::endl;
        
        // Test different matrix sizes and densities (similar to paper's evaluation)
        std::vector<uint32_t> sizes = {128, 256, 512, 1024};
        std::vector<double> densities = {0.001, 0.01, 0.05, 0.1}; // Very sparse to moderately sparse
        
        for (auto size : sizes) {
            for (auto density : densities) {
                std::string name = "synthetic_" + std::to_string(size) + "_" + 
                                 std::to_string((int)(density * 10000)) + "bp";
                
                auto result = run_single_benchmark(name, size, density, false);
                results.push_back(result);
                result.print();
            }
        }
    }
    
    void run_rmat_benchmarks() {
        std::cout << "=== Running OuterSPACE R-MAT Benchmarks ===" << std::endl;
        
        // R-MAT matrices (power-law graphs)
        std::vector<std::pair<uint32_t, uint32_t>> rmat_configs = {
            {5000, 100000}, {10000, 100000}, {20000, 100000}, {40000, 100000}
        };
        
        for (const auto& config : rmat_configs) {
            uint32_t vertices = config.first;
            uint32_t edges = config.second;
            
            std::string name = "rmat_" + std::to_string(vertices) + "_" + std::to_string(edges);
            
            auto result = run_rmat_benchmark(name, vertices, edges);
            results.push_back(result);
            result.print();
        }
    }
    
    BenchmarkResult run_single_benchmark(const std::string& name, uint32_t size, 
                                        double density, bool symmetric = true) {
        std::cout << "Running benchmark: " << name << " (" << size << "×" << size << 
                     ", density=" << std::fixed << std::setprecision(4) << density * 100.0 << "%)" << std::endl;
        
        // Generate test matrix
        auto elements = OuterSpaceMatrixGenerator::generate_random_matrix(size, size, density, 42);
        
        std::cout << "  Generated matrix: " << elements.size() << " non-zeros" << std::endl;
        
        // Create and run simulation
        return execute_simulation(name, elements, size, size, density);
    }
    
    BenchmarkResult run_rmat_benchmark(const std::string& name, uint32_t vertices, uint32_t edges) {
        std::cout << "Running R-MAT benchmark: " << name << " (" << vertices << " vertices, " 
                  << edges << " edges)" << std::endl;
        
        // Generate R-MAT matrix
        auto elements = OuterSpaceMatrixGenerator::generate_rmat_matrix(vertices, edges);
        
        double density = (double)elements.size() / (vertices * vertices);
        
        std::cout << "  Generated R-MAT: " << elements.size() << " non-zeros (density=" 
                  << std::fixed << std::setprecision(6) << density * 100.0 << "%)" << std::endl;
        
        // Execute simulation using helper
        return execute_simulation(name, elements, vertices, vertices, density);
    }
    
    void print_summary() {
        if (results.empty()) {
            std::cout << "No benchmark results available." << std::endl;
            return;
        }
        
        std::cout << "\n=== OuterSPACE Benchmark Summary ===" << std::endl;
        std::cout << "Total benchmarks: " << results.size() << std::endl;
        
        // Calculate averages
        double avg_gflops = 0.0;
        double avg_pe_utilization = 0.0;
        double avg_bandwidth_utilization = 0.0;
        
        for (const auto& result : results) {
            if (result.cycles > 0) {
                double gflops = (double)(result.multiply_ops + result.merge_ops) / result.cycles * 
                               OuterSpaceConfig::PE_CLOCK_FREQ_GHZ / 1000.0;
                avg_gflops += gflops;
            }
            avg_pe_utilization += result.pe_utilization;
            avg_bandwidth_utilization += result.bandwidth_utilization;
        }
        
        avg_gflops /= results.size();
        avg_pe_utilization /= results.size();
        avg_bandwidth_utilization /= results.size();
        
        std::cout << "Average Performance: " << std::fixed << std::setprecision(3) << avg_gflops << " GFLOPS" << std::endl;
        std::cout << "Average PE Utilization: " << std::fixed << std::setprecision(2) << avg_pe_utilization << "%" << std::endl;
        std::cout << "Average Bandwidth Utilization: " << std::fixed << std::setprecision(2) << avg_bandwidth_utilization << "%" << std::endl;
        
        // Compare with target performance from paper
        std::cout << "Target Performance (Paper): " << OuterSpaceConfig::TARGET_PERFORMANCE_GFLOPS << " GFLOPS" << std::endl;
        if (avg_gflops > 0) {
            double performance_ratio = avg_gflops / OuterSpaceConfig::TARGET_PERFORMANCE_GFLOPS;
            std::cout << "Performance Ratio: " << std::fixed << std::setprecision(2) << performance_ratio << "×" << std::endl;
        }
    }
    
    void save_results(const std::string& filename) {
        std::ofstream file(filename);
        if (!file.is_open()) {
            std::cerr << "Error: Cannot create results file " << filename << std::endl;
            return;
        }
        
        file << "name,matrix_size,density,nnz,cycles,multiply_ops,merge_ops,hbm_accesses,pe_utilization,l0_hit_rate,l1_hit_rate,bandwidth_utilization,gflops\n";
        
        for (const auto& result : results) {
            double gflops = (result.cycles > 0) ? 
                (double)(result.multiply_ops + result.merge_ops) / result.cycles * OuterSpaceConfig::PE_CLOCK_FREQ_GHZ / 1000.0 : 0.0;
            
            file << result.name << ","
                 << result.matrix_size << ","
                 << result.density << ","
                 << result.nnz << ","
                 << result.cycles << ","
                 << result.multiply_ops << ","
                 << result.merge_ops << ","
                 << result.hbm_accesses << ","
                 << result.pe_utilization << ","
                 << result.l0_hit_rate << ","
                 << result.l1_hit_rate << ","
                 << result.bandwidth_utilization << ","
                 << gflops
                 << std::endl;
        }
        
        std::cout << "Results saved to " << filename << std::endl;
    }
    
    // Execute simulation (public method)
    BenchmarkResult execute_simulation(const std::string& name, const std::vector<SparseElement>& elements,
                                      uint32_t rows, uint32_t cols, double density) {
        OuterSpaceSystem system;
        
        if (!system.load_matrices(elements, rows, cols)) {
            return {};
        }
        
        if (!system.start_computation()) {
            return {};
        }
        
        uint64_t max_cycles = 5000;
        while (!system.is_complete() && system.get_performance_counters().total_cycles < max_cycles) {
            system.clock_update();
            system.clock_apply();
        }
        
        auto perf = system.get_performance_counters();
        
        BenchmarkResult result;
        result.name = name;
        result.matrix_size = rows;
        result.density = density;
        result.nnz = elements.size();
        result.cycles = perf.total_cycles;
        result.multiply_ops = perf.multiply_operations;
        result.merge_ops = perf.merge_operations;
        result.hbm_accesses = perf.hbm_reads + perf.hbm_writes;
        
        result.pe_utilization = (perf.pe_active_cycles + perf.pe_stall_cycles > 0) ?
            (double)perf.pe_active_cycles / (perf.pe_active_cycles + perf.pe_stall_cycles) * 100.0 : 0.0;
            
        result.l0_hit_rate = (perf.l0_cache_hits + perf.l0_cache_misses > 0) ?
            (double)perf.l0_cache_hits / (perf.l0_cache_hits + perf.l0_cache_misses) * 100.0 : 100.0;
            
        result.l1_hit_rate = (perf.l1_cache_hits + perf.l1_cache_misses > 0) ?
            (double)perf.l1_cache_hits / (perf.l1_cache_hits + perf.l1_cache_misses) * 100.0 : 100.0;
            
        result.bandwidth_utilization = perf.multiply_bandwidth_utilization;
        
        return result;
    }
    
private:
    BenchmarkResult execute_simulation_old(const std::string& name, const std::vector<SparseElement>& elements,
                                          uint32_t rows, uint32_t cols, double density) {
        
        // Create OuterSPACE system
        OuterSpaceSystem system;
        
        // Load matrix
        if (!system.load_matrices(elements, rows, cols)) {
            std::cerr << "Error: Failed to load matrix" << std::endl;
            return BenchmarkResult{};
        }
        
        // Start computation
        if (!system.start_computation()) {
            std::cerr << "Error: Failed to start computation" << std::endl;
            return BenchmarkResult{};
        }
        
        // Run simulation
        auto start_time = std::chrono::high_resolution_clock::now();
        
        uint64_t max_cycles = 10000; // Reasonable limit for simulation
        while (!system.is_complete() && system.get_performance_counters().total_cycles < max_cycles) {
            system.clock_update();
            system.clock_apply();
            
            // Progress indicator
            if (system.get_performance_counters().total_cycles % 1000 == 0) {
                std::cout << "  Cycles: " << system.get_performance_counters().total_cycles << "\r" << std::flush;
            }
        }
        
        auto end_time = std::chrono::high_resolution_clock::now();
        auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end_time - start_time);
        
        std::cout << std::endl; // New line after progress
        
        // Collect results
        auto perf = system.get_performance_counters();
        
        BenchmarkResult result;
        result.name = name;
        result.matrix_size = rows;
        result.density = density;
        result.nnz = elements.size();
        result.cycles = perf.total_cycles;
        result.multiply_ops = perf.multiply_operations;
        result.merge_ops = perf.merge_operations;
        result.hbm_accesses = perf.hbm_reads + perf.hbm_writes;
        
        // Calculate utilization rates
        if (perf.pe_active_cycles + perf.pe_stall_cycles > 0) {
            result.pe_utilization = (double)perf.pe_active_cycles / 
                                   (perf.pe_active_cycles + perf.pe_stall_cycles) * 100.0;
        } else {
            result.pe_utilization = 0.0;
        }
        
        if (perf.l0_cache_hits + perf.l0_cache_misses > 0) {
            result.l0_hit_rate = (double)perf.l0_cache_hits / 
                                (perf.l0_cache_hits + perf.l0_cache_misses) * 100.0;
        } else {
            result.l0_hit_rate = 100.0;
        }
        
        if (perf.l1_cache_hits + perf.l1_cache_misses > 0) {
            result.l1_hit_rate = (double)perf.l1_cache_hits / 
                                (perf.l1_cache_hits + perf.l1_cache_misses) * 100.0;
        } else {
            result.l1_hit_rate = 100.0;
        }
        
        result.bandwidth_utilization = perf.multiply_bandwidth_utilization; // Simplified
        
        std::cout << "  Simulation completed in " << duration.count() << " ms" << std::endl;
        
        return result;
    }
};

int main(int argc, char* argv[]) {
    std::cout << "OuterSPACE Cycle-Accurate Simulator" << std::endl;
    std::cout << "Based on: 'OuterSPACE: An Outer Product based Sparse Matrix Multiplication Accelerator'" << std::endl;
    std::cout << "Architecture configuration (Table 2):" << std::endl;
    std::cout << "  - 256 Processing Elements (16 tiles × 16 PEs)" << std::endl;
    std::cout << "  - 1.5 GHz PE clock speed" << std::endl;
    std::cout << "  - SPMD-style asynchronous processing" << std::endl;
    std::cout << "  - Reconfigurable cache/scratchpad memory" << std::endl;
    std::cout << "  - HBM 2.0 with 128 GB/s bandwidth" << std::endl;
    std::cout << "  - 32nm technology, 87 mm², 24W" << std::endl;
    std::cout << std::endl;
    
    if (argc > 1) {
        std::string arg = argv[1];
        
        if (arg == "--help" || arg == "-h") {
            std::cout << "Usage: " << argv[0] << " [options]" << std::endl;
            std::cout << "Options:" << std::endl;
            std::cout << "  --help, -h          Show this help message" << std::endl;
            std::cout << "  --benchmark, -b     Run full benchmark suite" << std::endl;
            std::cout << "  --rmat, -r          Run R-MAT benchmarks" << std::endl;
            std::cout << "  --quick, -q         Run quick test" << std::endl;
            std::cout << "  --file <matrix>     Load matrix from file" << std::endl;
            return 0;
        }
        
        if (arg == "--benchmark" || arg == "-b") {
            OuterSpaceBenchmark benchmark;
            benchmark.run_synthetic_benchmarks();
            benchmark.print_summary();
            benchmark.save_results("outerspace_benchmark_results.csv");
            return 0;
        }
        
        if (arg == "--rmat" || arg == "-r") {
            OuterSpaceBenchmark benchmark;
            benchmark.run_rmat_benchmarks();
            benchmark.print_summary();
            benchmark.save_results("outerspace_rmat_results.csv");
            return 0;
        }
        
        if (arg == "--quick" || arg == "-q") {
            std::cout << "Running quick test with small matrix..." << std::endl;
            
            OuterSpaceBenchmark benchmark;
            auto result = benchmark.run_single_benchmark("quick_test", 64, 0.05);
            result.print();
            return 0;
        }
        
        if (arg == "--file" && argc >= 3) {
            std::string filename = argv[2];
            
            std::cout << "Loading matrix from file: " << filename << std::endl;
            
            auto elements = OuterSpaceMatrixGenerator::load_matrix_from_file(filename);
            
            if (elements.empty()) {
                std::cerr << "Error: Failed to load matrix or matrix is empty" << std::endl;
                return 1;
            }
            
            // Find matrix dimensions
            uint32_t max_row = 0, max_col = 0;
            for (const auto& elem : elements) {
                max_row = std::max(max_row, elem.row);
                max_col = std::max(max_col, elem.col);
            }
            
            uint32_t size = std::max(max_row, max_col) + 1;
            double density = (double)elements.size() / (size * size);
            
            OuterSpaceBenchmark benchmark;
            BenchmarkResult result;
            result.name = "file_test";
            result.matrix_size = size;
            result.density = density;
            result.nnz = elements.size();
            
            // Execute simulation using helper
            result = benchmark.execute_simulation("file_test", elements, size, size, density);
            result.print();
            
            return 0;
        }
        
        if (arg == "--size" && argc >= 5) {
            // Parse --size N --density D
            int size = std::atoi(argv[2]);
            
            if (argc >= 5 && std::string(argv[3]) == "--density") {
                double density = std::atof(argv[4]);
                
                std::cout << "Running parametric OuterSPACE test:" << std::endl;
                std::cout << "  Matrix: " << size << "×" << size << std::endl;
                std::cout << "  Density: " << std::fixed << std::setprecision(4) 
                          << density*100 << "%" << std::endl;
                
                OuterSpaceBenchmark benchmark;
                auto result = benchmark.run_single_benchmark("outerspace_param", size, density);
                result.print();
                return 0;
            } else {
                std::cout << "Usage: --size N --density D" << std::endl;
                return 1;
            }
        }
    }
    
    // Default behavior: run demonstration
    std::cout << "Running OuterSPACE demonstration..." << std::endl;
    std::cout << "Use --help for more options." << std::endl;
    std::cout << std::endl;
    
    OuterSpaceBenchmark benchmark;
    auto result = benchmark.run_single_benchmark("demo", 128, 0.01);
    result.print();
    
    std::cout << "=== Architecture Comparison ===" << std::endl;
    std::cout << "OuterSPACE vs SpArch key differences:" << std::endl;
    std::cout << "• OuterSPACE: SPMD async processing, reconfigurable cache" << std::endl;
    std::cout << "• SpArch: Streaming merge tree, matrix condensing, Huffman scheduler" << std::endl;
    std::cout << "• Both: Outer product based sparse matrix multiplication" << std::endl;
    
    std::cout << "\nOuterSPACE demonstration completed successfully!" << std::endl;
    std::cout << "For comprehensive benchmarks, run with --benchmark option." << std::endl;
    
    return 0;
}

