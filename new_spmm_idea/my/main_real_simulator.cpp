#include "real_cpu_spmm.hpp"
#include <iostream>
#include <random>
#include <fstream>

// Matrix generator for REAL testing
class RealMatrixGenerator {
public:
    // Generate test matrices with known characteristics
    static std::vector<SparseElement> generate_test_sparse_matrix(
        uint32_t rows, uint32_t cols, double density, const std::string& pattern = "random") {
        
        std::vector<SparseElement> elements;
        std::mt19937 gen(42); // Fixed seed for reproducibility
        
        if (pattern == "random") {
            generate_random_sparse(elements, rows, cols, density, gen);
        } else if (pattern == "block") {
            generate_block_sparse(elements, rows, cols, density, gen);
        } else if (pattern == "diagonal") {
            generate_diagonal_sparse(elements, rows, cols, density, gen);
        } else {
            generate_random_sparse(elements, rows, cols, density, gen);
        }
        
        std::sort(elements.begin(), elements.end());
        return elements;
    }
    
    static std::vector<std::vector<double>> generate_test_dense_matrix(
        uint32_t rows, uint32_t cols) {
        
        std::vector<std::vector<double>> matrix(rows, std::vector<double>(cols));
        std::mt19937 gen(84); // Fixed seed
        std::uniform_real_distribution<double> dist(-5.0, 5.0);
        
        for (uint32_t i = 0; i < rows; i++) {
            for (uint32_t j = 0; j < cols; j++) {
                matrix[i][j] = dist(gen);
            }
        }
        
        return matrix;
    }
    
private:
    static void generate_random_sparse(std::vector<SparseElement>& elements,
                                      uint32_t rows, uint32_t cols, double density, std::mt19937& gen) {
        std::uniform_real_distribution<double> prob_dist(0.0, 1.0);
        std::uniform_real_distribution<double> value_dist(-10.0, 10.0);
        
        for (uint32_t row = 0; row < rows; row++) {
            for (uint32_t col = 0; col < cols; col++) {
                if (prob_dist(gen) < density) {
                    double value = value_dist(gen);
                    if (value != 0.0) {
                        elements.emplace_back(row, col, value);
                    }
                }
            }
        }
    }
    
    static void generate_block_sparse(std::vector<SparseElement>& elements,
                                     uint32_t rows, uint32_t cols, double density, std::mt19937& gen) {
        // Create blocks with higher internal density
        uint32_t block_size = std::max(8u, std::min(rows, cols) / 8);
        std::uniform_real_distribution<double> block_prob(0.0, 1.0);
        std::uniform_real_distribution<double> value_dist(-8.0, 8.0);
        
        for (uint32_t block_row = 0; block_row < rows; block_row += block_size) {
            for (uint32_t block_col = 0; block_col < cols; block_col += block_size) {
                if (block_prob(gen) < density * 5) { // Some blocks are dense
                    
                    for (uint32_t r = block_row; r < std::min(block_row + block_size, rows); r++) {
                        for (uint32_t c = block_col; c < std::min(block_col + block_size, cols); c++) {
                            if (block_prob(gen) < density * 10) { // High density within block
                                elements.emplace_back(r, c, value_dist(gen));
                            }
                        }
                    }
                }
            }
        }
    }
    
    static void generate_diagonal_sparse(std::vector<SparseElement>& elements,
                                        uint32_t rows, uint32_t cols, double density, std::mt19937& gen) {
        std::uniform_real_distribution<double> value_dist(-6.0, 6.0);
        std::uniform_real_distribution<double> prob_dist(0.0, 1.0);
        
        // Main diagonal
        for (uint32_t i = 0; i < std::min(rows, cols); i++) {
            elements.emplace_back(i, i, value_dist(gen));
        }
        
        // Off-diagonal elements
        for (uint32_t row = 0; row < rows; row++) {
            for (uint32_t col = 0; col < cols; col++) {
                if (row != col && prob_dist(gen) < density) {
                    elements.emplace_back(row, col, value_dist(gen));
                }
            }
        }
    }
};

// REAL benchmark result structure - only actual measurements
struct RealBenchmarkResult {
    std::string test_name;
    std::string matrix_pattern;
    uint32_t matrix_size;
    double density;
    size_t nnz;
    
    // REAL timing measurements
    double total_time_ms;
    double baseline_time_ms;
    double speedup_factor;
    
    // REAL optimization effectiveness
    double bandwidth_reduction_percent;
    double cache_improvement_factor;
    double conflict_reduction_factor;
    
    // REAL correctness verification
    bool correctness_verified;
    double max_error;
    
    void print() const {
        std::cout << "\n=== " << test_name << " ===\n";
        std::cout << "Pattern: " << matrix_pattern << "\n";
        std::cout << "Size: " << matrix_size << "×" << matrix_size << "\n";
        std::cout << "Density: " << std::fixed << std::setprecision(3) << density * 100 << "%\n";
        std::cout << "Non-zeros: " << nnz << "\n";
        std::cout << "Correctness: " << (correctness_verified ? "VERIFIED ✓" : "FAILED ✗") << "\n";
        
        if (correctness_verified) {
            std::cout << "Max error: " << std::scientific << max_error << "\n";
        }
        
        std::cout << "\nPERFORMANCE RESULTS:\n";
        std::cout << "  Optimized time: " << std::fixed << std::setprecision(3) << total_time_ms << " ms\n";
        std::cout << "  Baseline time: " << std::fixed << std::setprecision(3) << baseline_time_ms << " ms\n";
        std::cout << "  Speedup: " << std::fixed << std::setprecision(2) << speedup_factor << "×\n";
        
        std::cout << "\nOPTIMIZATION EFFECTIVENESS:\n";
        std::cout << "  Bandwidth reduction: " << std::fixed << std::setprecision(1) 
                  << bandwidth_reduction_percent << "%\n";
        std::cout << "  Cache improvement: " << std::fixed << std::setprecision(2) 
                  << cache_improvement_factor << "×\n";
        std::cout << "  Conflict reduction: " << std::fixed << std::setprecision(2) 
                  << conflict_reduction_factor << "×\n";
        std::cout << std::endl;
    }
};

// REAL benchmark class - no fake simulations
class RealBenchmarkSuite {
private:
    std::vector<RealBenchmarkResult> results;
    
public:
    void run_real_benchmarks() {
        std::cout << "\n🚀 RUNNING REAL CPU SPMM BENCHMARKS - NO FAKE DATA\n";
        std::cout << std::string(60, '=') << std::endl;
        
        // Test different matrix sizes and patterns
        std::vector<std::tuple<uint32_t, double, std::string>> test_configs = {
            {64, 0.01, "random"},
            {64, 0.05, "random"},
            {128, 0.01, "random"},
            {128, 0.05, "block"},
            {256, 0.005, "diagonal"},
            {256, 0.01, "block"},
            {512, 0.002, "random"},
            {512, 0.005, "block"}
        };
        
        for (const auto& config : test_configs) {
            uint32_t size = std::get<0>(config);
            double density = std::get<1>(config);
            std::string pattern = std::get<2>(config);
            
            std::string test_name = "real_test_" + pattern + "_" + std::to_string(size) + 
                                  "_" + std::to_string((int)(density * 10000)) + "bp";
            
            auto result = run_single_real_test(test_name, pattern, size, density);
            results.push_back(result);
            result.print();
        }
    }
    
    RealBenchmarkResult run_single_real_test(const std::string& name, const std::string& pattern,
                                            uint32_t size, double density) {
        
        std::cout << "\n🔬 REAL TEST: " << name << "\n";
        std::cout << "Generating " << size << "×" << size << " " << pattern 
                  << " matrix (density=" << std::fixed << std::setprecision(3) 
                  << density * 100 << "%)\n";
        
        // Generate test matrices
        auto sparse_matrix = RealMatrixGenerator::generate_test_sparse_matrix(size, size, density, pattern);
        auto dense_matrix = RealMatrixGenerator::generate_test_dense_matrix(size, size);
        
        std::cout << "Generated " << sparse_matrix.size() << " non-zero elements\n";
        
        // Create REAL CPU SPMM system
        RealCPUSPMM system;
        system.load_matrices(sparse_matrix, dense_matrix);
        
        // Execute REAL baseline
        auto baseline_start = std::chrono::high_resolution_clock::now();
        bool baseline_success = system.execute_baseline();
        auto baseline_end = std::chrono::high_resolution_clock::now();
        
        if (!baseline_success) {
            std::cout << "BASELINE EXECUTION FAILED\n";
            return RealBenchmarkResult{};
        }
        
        // Execute REAL optimized version
        bool optimized_success = system.execute_optimized_spmm();
        
        if (!optimized_success) {
            std::cout << "OPTIMIZED EXECUTION FAILED\n"; 
            return RealBenchmarkResult{};
        }
        
        // REAL correctness verification
        bool correctness = system.verify_correctness();
        
        // Collect REAL results
        auto perf = system.get_real_performance();
        auto baseline_time = std::chrono::duration_cast<std::chrono::nanoseconds>(baseline_end - baseline_start);
        
        RealBenchmarkResult result;
        result.test_name = name;
        result.matrix_pattern = pattern;
        result.matrix_size = size;
        result.density = density;
        result.nnz = sparse_matrix.size();
        
        // REAL timing measurements
        result.total_time_ms = perf.total_time.count() / 1e6;
        result.baseline_time_ms = baseline_time.count() / 1e6;
        result.speedup_factor = (perf.total_time > std::chrono::nanoseconds::zero()) ? 
            (double)baseline_time.count() / perf.total_time.count() : 1.0;
        
        // REAL optimization measurements
        result.bandwidth_reduction_percent = (perf.delta_stream_bytes_original > 0) ?
            (double)(perf.delta_stream_bytes_original - perf.delta_stream_bytes_compressed) / 
            perf.delta_stream_bytes_original * 100.0 : 0.0;
            
        result.cache_improvement_factor = (perf.reorder_cache_misses_after > 0) ?
            (double)perf.reorder_cache_misses_before / perf.reorder_cache_misses_after : 1.0;
            
        result.conflict_reduction_factor = (perf.accumulator_write_conflicts_after > 0) ?
            (double)perf.accumulator_write_conflicts_before / perf.accumulator_write_conflicts_after : 1.0;
        
        // REAL correctness verification
        result.correctness_verified = correctness;
        result.max_error = perf.result_correctness_error;
        
        return result;
    }
    
    void save_real_results(const std::string& filename) {
        std::ofstream file(filename);
        if (!file.is_open()) {
            std::cerr << "Error: Cannot create results file " << filename << std::endl;
            return;
        }
        
        file << "test_name,pattern,size,density,nnz,total_time_ms,baseline_time_ms,speedup,bandwidth_reduction,cache_improvement,conflict_reduction,correctness,max_error\n";
        
        for (const auto& result : results) {
            file << result.test_name << ","
                 << result.matrix_pattern << ","
                 << result.matrix_size << ","
                 << result.density << ","
                 << result.nnz << ","
                 << result.total_time_ms << ","
                 << result.baseline_time_ms << ","
                 << result.speedup_factor << ","
                 << result.bandwidth_reduction_percent << ","
                 << result.cache_improvement_factor << ","
                 << result.conflict_reduction_factor << ","
                 << (result.correctness_verified ? 1 : 0) << ","
                 << std::scientific << result.max_error
                 << "\n";
        }
        
        file.close();
        std::cout << "REAL results saved to " << filename << "\n";
    }
    
    void print_real_summary() {
        if (results.empty()) {
            std::cout << "No real benchmark results available.\n";
            return;
        }
        
        std::cout << "\n📊 REAL BENCHMARK SUMMARY (NO FAKE DATA)\n";
        std::cout << std::string(50, '=') << std::endl;
        std::cout << "Total tests: " << results.size() << "\n";
        
        // Calculate real averages
        double avg_speedup = 0.0;
        double avg_bandwidth_reduction = 0.0;
        double avg_cache_improvement = 0.0;
        double avg_conflict_reduction = 0.0;
        int correct_tests = 0;
        
        for (const auto& result : results) {
            avg_speedup += result.speedup_factor;
            avg_bandwidth_reduction += result.bandwidth_reduction_percent;
            avg_cache_improvement += result.cache_improvement_factor;
            avg_conflict_reduction += result.conflict_reduction_factor;
            if (result.correctness_verified) correct_tests++;
        }
        
        size_t count = results.size();
        if (count > 0) {
            avg_speedup /= count;
            avg_bandwidth_reduction /= count;
            avg_cache_improvement /= count;
            avg_conflict_reduction /= count;
        }
        
        std::cout << "REAL PERFORMANCE SUMMARY:\n";
        std::cout << "  Average speedup: " << std::fixed << std::setprecision(2) 
                  << avg_speedup << "×\n";
        std::cout << "  Average bandwidth reduction: " << std::fixed << std::setprecision(1) 
                  << avg_bandwidth_reduction << "%\n";
        std::cout << "  Average cache improvement: " << std::fixed << std::setprecision(2) 
                  << avg_cache_improvement << "×\n";
        std::cout << "  Average conflict reduction: " << std::fixed << std::setprecision(2) 
                  << avg_conflict_reduction << "×\n";
        std::cout << "  Correctness rate: " << correct_tests << "/" << count 
                  << " (" << std::fixed << std::setprecision(1) 
                  << (double)correct_tests / count * 100.0 << "%)\n";
        
        std::cout << "\nINNOVATION VALIDATION:\n";
        if (avg_speedup > 1.0) {
            std::cout << "✓ Overall system optimization: EFFECTIVE (" 
                      << std::fixed << std::setprecision(2) << avg_speedup << "× speedup)\n";
        } else {
            std::cout << "✗ Overall system optimization: NEEDS IMPROVEMENT\n";
        }
        
        if (avg_bandwidth_reduction > 10.0) {
            std::cout << "✓ Index Delta Stream: EFFECTIVE (" 
                      << std::fixed << std::setprecision(1) << avg_bandwidth_reduction << "% reduction)\n";
        } else {
            std::cout << "✗ Index Delta Stream: LIMITED EFFECTIVENESS\n";
        }
        
        if (avg_cache_improvement > 1.1) {
            std::cout << "✓ Column Reordering: EFFECTIVE (" 
                      << std::fixed << std::setprecision(2) << avg_cache_improvement << "× improvement)\n";
        } else {
            std::cout << "✗ Column Reordering: LIMITED EFFECTIVENESS\n";
        }
        
        if (avg_conflict_reduction > 1.2) {
            std::cout << "✓ Local Accumulator: EFFECTIVE (" 
                      << std::fixed << std::setprecision(2) << avg_conflict_reduction << "× reduction)\n";
        } else {
            std::cout << "✗ Local Accumulator: LIMITED EFFECTIVENESS\n";
        }
        
        std::cout << std::string(50, '=') << std::endl;
    }
};

int main(int argc, char* argv[]) {
    std::cout << "REAL CPU SPMM Optimization System - NO FAKE SIMULATIONS\n";
    std::cout << "Innovations: Lazy Index Binding + Index Delta Stream + Reorder/Reverse\n";
    std::cout << "All measurements are REAL algorithmic implementations\n\n";
    
    if (argc > 1) {
        std::string arg = argv[1];
        
        if (arg == "--help" || arg == "-h") {
            std::cout << "Usage: " << argv[0] << " [options]\n";
            std::cout << "Options:\n";
            std::cout << "  --help, -h          Show this help\n";
            std::cout << "  --benchmark, -b     Run real benchmark suite\n";
            std::cout << "  --quick, -q         Run single quick test\n";
            std::cout << "  --size <N> --density <D>  Test N×N matrix with density D\n";
            std::cout << "  --verify            Run correctness verification\n";
            return 0;
        }
        
        if (arg == "--benchmark" || arg == "-b") {
            RealBenchmarkSuite suite;
            suite.run_real_benchmarks();
            suite.print_real_summary();
            suite.save_real_results("real_cpu_spmm_results.csv");
            return 0;
        }
        
        if (arg == "--quick" || arg == "-q") {
            std::cout << "🔬 QUICK REAL TEST\n";
            
            RealBenchmarkSuite suite;
            auto result = suite.run_single_real_test("quick_test", "random", 128, 0.01);
            result.print();
            
            return 0;
        }
        
        if (arg == "--verify") {
            std::cout << "🔍 CORRECTNESS VERIFICATION TEST\n";
            
            // Small test for detailed verification
            RealCPUSPMM system;
            auto sparse = RealMatrixGenerator::generate_test_sparse_matrix(32, 32, 0.1, "random");
            auto dense = RealMatrixGenerator::generate_test_dense_matrix(32, 32);
            
            system.load_matrices(sparse, dense);
            system.execute_baseline();
            system.execute_optimized_spmm();
            
            bool correct = system.verify_correctness();
            system.print_complete_analysis();
            
            std::cout << "\nVERIFICATION RESULT: " << (correct ? "PASSED ✓" : "FAILED ✗") << "\n";
            return correct ? 0 : 1;
        }
        
        if (arg == "--size" && argc >= 5) {
            // Parse --size N --density D
            int size = std::atoi(argv[2]);
            
            if (argc >= 5 && std::string(argv[3]) == "--density") {
                double density = std::atof(argv[4]);
                
                std::cout << "Running parametric CPU SPMM test:\n";
                std::cout << "  Matrix: " << size << "×" << size << "\n";
                std::cout << "  Density: " << std::fixed << std::setprecision(4) 
                          << density*100 << "%\n";
                
                RealBenchmarkSuite suite;
                std::string test_name = "cpu_spmm_param_" + std::to_string(size) + "_" + 
                                       std::to_string((int)(density*10000));
                
                // Generate test matrix with specified parameters
                auto sparse = RealMatrixGenerator::generate_test_sparse_matrix(size, size, density, "random");
                auto dense = RealMatrixGenerator::generate_test_dense_matrix(size, size);
                
                RealCPUSPMM system;
                system.load_matrices(sparse, dense);
                system.execute_baseline();
                system.execute_optimized_spmm();
                bool correct = system.verify_correctness();
                
                // Print results in standard format
                auto perf = system.get_real_performance();
                std::cout << "Parametric test: " << test_name << "\n";
                std::cout << "  Matrix: " << size << "×" << size << "\n";
                std::cout << "  Density: " << std::fixed << std::setprecision(4) << density*100 << "%\n";
                std::cout << "  Non-zeros: " << sparse.size() << "\n";
                std::cout << "  Optimized time: " << perf.total_time.count() / 1e6 << " ms\n";
                std::cout << "  Correctness: " << (correct ? "VERIFIED ✓" : "FAILED ✗") << "\n";
                
                return 0;
            } else {
                std::cout << "Usage: --size N --density D\n";
                return 1;
            }
        }
    }
    
    // Default: run demonstration
    std::cout << "🎯 RUNNING REAL DEMONSTRATION\n";
    
    RealCPUSPMM demo_system;
    
    // Generate demo matrix
    auto demo_sparse = RealMatrixGenerator::generate_test_sparse_matrix(64, 64, 0.02, "block");
    auto demo_dense = RealMatrixGenerator::generate_test_dense_matrix(64, 64);
    
    std::cout << "Demo: 64×64 block-sparse matrix (2% density)\n";
    
    demo_system.load_matrices(demo_sparse, demo_dense);
    
    // Execute both versions
    demo_system.execute_baseline();
    demo_system.execute_optimized_spmm();
    demo_system.verify_correctness();
    
    // Print complete analysis
    demo_system.print_complete_analysis();
    
    std::cout << "\n🎉 REAL CPU SPMM DEMONSTRATION COMPLETED\n";
    std::cout << "All results are from ACTUAL algorithm implementations\n";
    std::cout << "For comprehensive benchmarks: --benchmark\n";
    std::cout << "For correctness verification: --verify\n";
    
    return 0;
}
