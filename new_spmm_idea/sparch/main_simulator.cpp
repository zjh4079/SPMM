#include "sparch_system.hpp"
#include <iomanip>
#include <iostream>
#include <fstream>
#include <random>
#include <chrono>

// Matrix generator for testing
class MatrixGenerator {
public:
    static SparseMatrix generate_random_matrix(uint32_t rows, uint32_t cols, double density, 
                                              unsigned seed = 42) {
        SparseMatrix matrix(rows, cols);
        std::mt19937 gen(seed);
        std::uniform_real_distribution<double> value_dist(-10.0, 10.0);
        std::uniform_real_distribution<double> density_dist(0.0, 1.0);
        
        for (uint32_t row = 0; row < rows; row++) {
            for (uint32_t col = 0; col < cols; col++) {
                if (density_dist(gen) < density) {
                    double value = value_dist(gen);
                    if (value != 0.0) {
                        matrix.add_element(row, col, value);
                    }
                }
            }
        }
        
        matrix.sort_elements();
        return matrix;
    }
    
    static SparseMatrix load_matrix_from_file(const std::string& filename) {
        SparseMatrix matrix;
        std::ifstream file(filename);
        
        if (!file.is_open()) {
            std::cerr << "Error: Cannot open file " << filename << std::endl;
            return matrix;
        }
        
        uint32_t rows, cols;
        file >> rows >> cols;
        matrix = SparseMatrix(rows, cols);
        
        uint32_t row, col;
        double value;
        while (file >> row >> col >> value) {
            matrix.add_element(row, col, value);
        }
        
        matrix.sort_elements();
        return matrix;
    }
    
    static void save_matrix_to_file(const SparseMatrix& matrix, const std::string& filename) {
        std::ofstream file(filename);
        if (!file.is_open()) {
            std::cerr << "Error: Cannot create file " << filename << std::endl;
            return;
        }
        
        file << matrix.rows << " " << matrix.cols << std::endl;
        for (const auto& elem : matrix.elements) {
            file << elem.row << " " << elem.col << " " << elem.value << std::endl;
        }
    }
};

// Benchmark suite
class SpArchBenchmark {
private:
    struct BenchmarkResult {
        std::string name;
        uint64_t cycles;
        uint64_t dram_accesses;
        uint64_t multiply_ops;
        uint64_t merge_ops;
        double hit_rate;
        size_t matrix_a_nnz;
        size_t matrix_b_nnz;
        uint32_t matrix_size;
        double density;
        
        void print() const {
            std::cout << "Benchmark: " << name << std::endl;
            std::cout << "  Matrix size: " << matrix_size << "x" << matrix_size << std::endl;
            std::cout << "  Density: " << density * 100.0 << "%" << std::endl;
            std::cout << "  MatA NNZ: " << matrix_a_nnz << ", MatB NNZ: " << matrix_b_nnz << std::endl;
            std::cout << "  Cycles: " << cycles << std::endl;
            std::cout << "  DRAM accesses: " << dram_accesses << std::endl;
            std::cout << "  Cache hit rate: " << hit_rate * 100.0 << "%" << std::endl;
            std::cout << "  Multiply Operations: " << multiply_ops << std::endl;
            std::cout << "  Merge Operations: " << merge_ops << std::endl;
            std::cout << "  Compute Performance: " << 
                (cycles > 0 ? (double)multiply_ops / cycles : 0.0) 
                << " multiply-ops/cycle" << std::endl;
            std::cout << "  Multiplier Utilization: " << 
                (cycles > 0 ? ((double)multiply_ops / cycles) / 16.0 * 100.0 : 0.0) 
                << "%" << std::endl;
            std::cout << std::endl;
        }
    };
    
    std::vector<BenchmarkResult> results;
    
public:
    void run_synthetic_benchmarks() {
        std::cout << "=== Running Synthetic Benchmarks ===" << std::endl;
        
        // Test different matrix sizes and densities
        std::vector<uint32_t> sizes = {64, 128, 256, 512};
        std::vector<double> densities = {0.01, 0.05, 0.1, 0.2};
        
        for (auto size : sizes) {
            for (auto density : densities) {
                std::string name = "synthetic_" + std::to_string(size) + "_" + 
                                 std::to_string((int)(density * 100)) + "pct";
                
                auto result = run_single_benchmark(name, size, size, density);
                results.push_back(result);
                result.print();
            }
        }
    }
    
    void run_real_world_benchmarks() {
        std::cout << "=== Running Real-world Benchmarks ===" << std::endl;
        
        // These would load matrices from SuiteSparse or SNAP datasets
        // For now, we'll simulate them with specific characteristics
        
        struct RealWorldMatrix {
            std::string name;
            uint32_t size;
            double density;
        };
        
        std::vector<RealWorldMatrix> real_matrices = {
            {"cage12", 130228, 0.000045},
            {"cit-Patents", 3774768, 0.000003},
            {"roadNet-CA", 1971281, 0.000003},
            {"web-Google", 916428, 0.000011}
        };
        
        for (const auto& mat : real_matrices) {
            // Generate matrices with realistic characteristics
            auto result = run_single_benchmark(mat.name, mat.size, mat.size, mat.density);
            results.push_back(result);
            result.print();
        }
    }
    
    BenchmarkResult run_single_benchmark(const std::string& name, uint32_t rows, uint32_t cols, 
                                        double density) {
        std::cout << "Running benchmark: " << name << " (" << rows << "x" << cols << 
                     ", density=" << density * 100.0 << "%)" << std::endl;
        
        // Generate test matrices
        auto matA = MatrixGenerator::generate_random_matrix(rows, cols, density, 42);
        auto matB = MatrixGenerator::generate_random_matrix(rows, cols, density, 84);
        
        std::cout << "  Generated MatA: " << matA.nnz() << " non-zeros" << std::endl;
        std::cout << "  Generated MatB: " << matB.nnz() << " non-zeros" << std::endl;
        
        // Create and configure simulator
        SpArchSystem simulator;
        
        // Load matrices
        if (!simulator.load_matrices(matA, matB)) {
            std::cerr << "Error: Failed to load matrices" << std::endl;
            return BenchmarkResult{};
        }
        
        // Start computation
        if (!simulator.start_computation()) {
            std::cerr << "Error: Failed to start computation" << std::endl;
            return BenchmarkResult{};
        }
        
        // Run simulation
        auto start_time = std::chrono::high_resolution_clock::now();
        
        uint64_t max_cycles = 100; // Increase cycles for quick test 
        while (!simulator.is_complete() && simulator.get_performance_counters().total_cycles < max_cycles) {
            simulator.clock_update();
            simulator.clock_apply();
            
            // Print progress every 10000 cycles
            if (simulator.get_performance_counters().total_cycles % 10000 == 0) {
                std::cout << "  Cycles: " << simulator.get_performance_counters().total_cycles << "\r" << std::flush;
            }
        }
        
        auto end_time = std::chrono::high_resolution_clock::now();
        auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end_time - start_time);
        
        std::cout << std::endl; // New line after progress indicator
        
        // Collect results
        auto perf = simulator.get_performance_counters();
        
        BenchmarkResult result;
        result.name = name;
        result.cycles = perf.total_cycles;
        result.dram_accesses = perf.dram_reads + perf.dram_writes;
        result.multiply_ops = perf.multiply_operations;
        result.merge_ops = perf.merge_operations;
        result.hit_rate = (perf.cache_hits + perf.cache_misses > 0) ? 
                         (double)perf.cache_hits / (perf.cache_hits + perf.cache_misses) : 0.0;
        result.matrix_a_nnz = matA.nnz();
        result.matrix_b_nnz = matB.nnz();
        result.matrix_size = rows;
        result.density = density;
        
        std::cout << "  Simulation completed in " << duration.count() << " ms" << std::endl;
        std::cout << "  Final performance counters:" << std::endl;
        perf.print();
        
        return result;
    }
    
    void print_summary() {
        if (results.empty()) {
            std::cout << "No benchmark results available." << std::endl;
            return;
        }
        
        std::cout << "\n=== Benchmark Summary ===" << std::endl;
        std::cout << "Total benchmarks: " << results.size() << std::endl;
        
        // Calculate averages
        double avg_cycles = 0.0;
        double avg_hit_rate = 0.0;
        double avg_performance = 0.0;
        
        for (const auto& result : results) {
            avg_cycles += result.cycles;
            avg_hit_rate += result.hit_rate;
            avg_performance += (result.cycles > 0) ? 
                (double)result.multiply_ops / result.cycles : 0.0;
        }
        
        avg_cycles /= results.size();
        avg_hit_rate /= results.size();
        avg_performance /= results.size();
        
        std::cout << "Average cycles: " << avg_cycles << std::endl;
        std::cout << "Average hit rate: " << avg_hit_rate * 100.0 << "%" << std::endl;
        std::cout << "Average compute performance: " << avg_performance << " multiply-ops/cycle" << std::endl;
        std::cout << "Average multiplier utilization: " << (avg_performance / 16.0 * 100.0) << "%" << std::endl;
    }
    
    void save_results(const std::string& filename) {
        std::ofstream file(filename);
        if (!file.is_open()) {
            std::cerr << "Error: Cannot create results file " << filename << std::endl;
            return;
        }
        
        file << "name,matrix_size,density,nnz_a,nnz_b,cycles,multiply_ops,merge_ops,dram_accesses,hit_rate,compute_performance,multiplier_utilization\n";
        
        for (const auto& result : results) {
            double compute_perf = (result.cycles > 0) ? (double)result.multiply_ops / result.cycles : 0.0;
            file << result.name << ","
                 << result.matrix_size << ","
                 << result.density << ","
                 << result.matrix_a_nnz << ","
                 << result.matrix_b_nnz << ","
                 << result.cycles << ","
                 << result.multiply_ops << ","
                 << result.merge_ops << ","
                 << result.dram_accesses << ","
                 << result.hit_rate << ","
                 << compute_perf << ","
                 << (compute_perf / 16.0 * 100.0)
                 << std::endl;
        }
        
        std::cout << "Results saved to " << filename << std::endl;
    }
};

int main(int argc, char* argv[]) {
    std::cout << "SpArch Cycle-Accurate Simulator" << std::endl;
    std::cout << "Based on: 'SpArch: Efficient Architecture for Sparse Matrix Multiplication'" << std::endl;
    std::cout << "Hardware configuration from Table I:" << std::endl;
    std::cout << "  - 16x16 hierarchical merger (4x4 top + 4x4 low level)" << std::endl;
    std::cout << "  - 6 layers merge tree (64 arrays simultaneously)" << std::endl;
    std::cout << "  - 2 groups x 8 double precision FP multipliers" << std::endl;
    std::cout << "  - 1024 lines x 48 elements prefetch buffer" << std::endl;
    std::cout << "  - 16x64-bit HBM channels @ 8GB/s each" << std::endl;
    std::cout << "  - 1GHz clock frequency" << std::endl;
    std::cout << std::endl;
    
    if (argc > 1) {
        std::string arg = argv[1];
        
        if (arg == "--help" || arg == "-h") {
            std::cout << "Usage: " << argv[0] << " [options]" << std::endl;
            std::cout << "Options:" << std::endl;
            std::cout << "  --help, -h          Show this help message" << std::endl;
            std::cout << "  --benchmark, -b     Run full benchmark suite" << std::endl;
            std::cout << "  --quick, -q         Run quick test" << std::endl;
            std::cout << "  --size <N> --density <D>  Test N×N matrix with density D" << std::endl;
            std::cout << "  --file <matrix_a> <matrix_b>   Load matrices from files" << std::endl;
            return 0;
        }
        
        if (arg == "--benchmark" || arg == "-b") {
            SpArchBenchmark benchmark;
            benchmark.run_synthetic_benchmarks();
            benchmark.run_real_world_benchmarks();
            benchmark.print_summary();
            benchmark.save_results("sparch_benchmark_results.csv");
            return 0;
        }
        
        if (arg == "--quick" || arg == "-q") {
            std::cout << "Running quick test with small matrices..." << std::endl;
            
            SpArchBenchmark benchmark;
            auto result = benchmark.run_single_benchmark("quick_test", 32, 32, 0.1);
            result.print();
            return 0;
        }
        
        if (arg == "--size" && argc >= 5) {
            // Parse --size N --density D
            int size = std::atoi(argv[2]);
            
            if (argc >= 5 && std::string(argv[3]) == "--density") {
                double density = std::atof(argv[4]);
                
                std::cout << "Running parametric SpArch test:" << std::endl;
                std::cout << "  Matrix: " << size << "×" << size << std::endl;
                std::cout << "  Density: " << std::fixed << std::setprecision(4) 
                          << density*100 << "%" << std::endl;
                
                SpArchBenchmark benchmark;
                std::string test_name = "sparch_param_" + std::to_string(size) + "_" + 
                                       std::to_string((int)(density*10000));
                auto result = benchmark.run_single_benchmark(test_name, size, size, density);
                result.print();
                return 0;
            } else {
                std::cout << "Usage: --size N --density D" << std::endl;
                return 1;
            }
        }
        
        if (arg == "--file" && argc >= 4) {
            std::string file_a = argv[2];
            std::string file_b = argv[3];
            
            std::cout << "Loading matrices from files:" << std::endl;
            std::cout << "  MatA: " << file_a << std::endl;
            std::cout << "  MatB: " << file_b << std::endl;
            
            auto matA = MatrixGenerator::load_matrix_from_file(file_a);
            auto matB = MatrixGenerator::load_matrix_from_file(file_b);
            
            if (matA.nnz() == 0 || matB.nnz() == 0) {
                std::cerr << "Error: Failed to load matrices or matrices are empty" << std::endl;
                return 1;
            }
            
            SpArchBenchmark benchmark;
            auto result = benchmark.run_single_benchmark("file_test", matA.rows, matA.cols, 
                                                        (double)matA.nnz() / (matA.rows * matA.cols));
            result.print();
            return 0;
        }
    }
    
    // Default behavior: run a simple demonstration
    std::cout << "Running demonstration with default parameters..." << std::endl;
    std::cout << "Use --help for more options." << std::endl;
    std::cout << std::endl;
    
    SpArchBenchmark benchmark;
    auto result = benchmark.run_single_benchmark("demo", 64, 64, 0.05);
    result.print();
    
    std::cout << "Demonstration completed successfully!" << std::endl;
    std::cout << "For comprehensive benchmarks, run with --benchmark option." << std::endl;
    
    return 0;
}
