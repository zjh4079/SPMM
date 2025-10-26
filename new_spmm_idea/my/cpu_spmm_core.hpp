#ifndef CPU_SPMM_CORE_HPP
#define CPU_SPMM_CORE_HPP

#include <vector>
#include <unordered_map>
#include <iostream>
#include <chrono>
#include <cassert>
#include <algorithm>
#include <set>
#include <iomanip>

// Core data structures - NO FAKE SIMULATION
struct SparseElement {
    uint32_t row;
    uint32_t col;
    double value;
    
    SparseElement(uint32_t r = 0, uint32_t c = 0, double v = 0.0) 
        : row(r), col(c), value(v) {}
    
    bool operator<(const SparseElement& other) const {
        if (row != other.row) return row < other.row;
        return col < other.col;
    }
    
    bool operator==(const SparseElement& other) const {
        return row == other.row && col == other.col;
    }
};

// REAL Performance Counters - only actual measured values
struct RealPerformanceCounters {
    // Actual algorithm execution metrics
    uint64_t lazy_binding_index_lookups;        // Actual lazy binding operations
    uint64_t delta_stream_bytes_original;       // Original index bytes
    uint64_t delta_stream_bytes_compressed;     // Compressed index bytes  
    uint64_t reorder_cache_misses_before;       // Cache misses before reorder
    uint64_t reorder_cache_misses_after;        // Cache misses after reorder
    uint64_t accumulator_write_conflicts_before; // Write conflicts before accumulator
    uint64_t accumulator_write_conflicts_after;  // Write conflicts after accumulator
    uint64_t pipeline_stages_completed;         // Actual pipeline completions
    
    // Timing measurements (using std::chrono)
    std::chrono::nanoseconds lazy_binding_time;
    std::chrono::nanoseconds delta_stream_encode_time;
    std::chrono::nanoseconds delta_stream_decode_time;
    std::chrono::nanoseconds reorder_time;
    std::chrono::nanoseconds reverse_reorder_time;
    std::chrono::nanoseconds computation_time;
    std::chrono::nanoseconds total_time;
    
    // Mathematical verification
    double result_correctness_error;            // Error compared to baseline
    bool mathematical_equivalence_verified;    // Strict correctness check
    
    RealPerformanceCounters() { reset(); }
    
    void reset() {
        lazy_binding_index_lookups = 0;
        delta_stream_bytes_original = 0;
        delta_stream_bytes_compressed = 0;
        reorder_cache_misses_before = 0;
        reorder_cache_misses_after = 0;
        accumulator_write_conflicts_before = 0;
        accumulator_write_conflicts_after = 0;
        pipeline_stages_completed = 0;
        
        lazy_binding_time = std::chrono::nanoseconds::zero();
        delta_stream_encode_time = std::chrono::nanoseconds::zero();
        delta_stream_decode_time = std::chrono::nanoseconds::zero();
        reorder_time = std::chrono::nanoseconds::zero();
        reverse_reorder_time = std::chrono::nanoseconds::zero();
        computation_time = std::chrono::nanoseconds::zero();
        total_time = std::chrono::nanoseconds::zero();
        
        result_correctness_error = 0.0;
        mathematical_equivalence_verified = false;
    }
    
    void print_real_results() const {
        std::cout << "=== REAL CPU SPMM Performance Results ===\n";
        
        // Lazy binding effectiveness
        if (lazy_binding_index_lookups > 0) {
            std::cout << "Lazy Index Binding:\n";
            std::cout << "  Index lookups performed: " << lazy_binding_index_lookups << "\n";
            std::cout << "  Execution time: " << lazy_binding_time.count() / 1e6 << " ms\n";
        }
        
        // Delta stream compression
        if (delta_stream_bytes_original > 0 && delta_stream_bytes_compressed > 0) {
            double compression_ratio = (double)delta_stream_bytes_original / delta_stream_bytes_compressed;
            double bandwidth_savings = (double)(delta_stream_bytes_original - delta_stream_bytes_compressed) / 
                                      delta_stream_bytes_original * 100.0;
            
            std::cout << "Index Delta Stream:\n";
            std::cout << "  Original bytes: " << delta_stream_bytes_original << "\n";
            std::cout << "  Compressed bytes: " << delta_stream_bytes_compressed << "\n";
            std::cout << "  Compression ratio: " << std::fixed << std::setprecision(2) << compression_ratio << ":1\n";
            std::cout << "  Bandwidth savings: " << std::fixed << std::setprecision(1) << bandwidth_savings << "%\n";
            std::cout << "  Encode time: " << delta_stream_encode_time.count() / 1e6 << " ms\n";
            std::cout << "  Decode time: " << delta_stream_decode_time.count() / 1e6 << " ms\n";
        }
        
        // Reorder optimization effectiveness
        if (reorder_cache_misses_before > 0 && reorder_cache_misses_after > 0) {
            double cache_improvement = (double)reorder_cache_misses_before / reorder_cache_misses_after;
            
            std::cout << "Column Reorder Optimization:\n";
            std::cout << "  Cache misses before: " << reorder_cache_misses_before << "\n";
            std::cout << "  Cache misses after: " << reorder_cache_misses_after << "\n";
            std::cout << "  Cache improvement: " << std::fixed << std::setprecision(2) << cache_improvement << "×\n";
            std::cout << "  Reorder time: " << reorder_time.count() / 1e6 << " ms\n";
            std::cout << "  Reverse reorder time: " << reverse_reorder_time.count() / 1e6 << " ms\n";
        }
        
        // Accumulator effectiveness  
        if (accumulator_write_conflicts_before > 0 || accumulator_write_conflicts_after > 0) {
            double conflict_reduction = (accumulator_write_conflicts_before > 0) ? 
                (double)accumulator_write_conflicts_before / 
                std::max(1ULL, accumulator_write_conflicts_after) : 1.0;
                
            std::cout << "Local Accumulator:\n";
            std::cout << "  Write conflicts before: " << accumulator_write_conflicts_before << "\n";
            std::cout << "  Write conflicts after: " << accumulator_write_conflicts_after << "\n";
            std::cout << "  Conflict reduction: " << std::fixed << std::setprecision(2) << conflict_reduction << "×\n";
        }
        
        // Overall performance
        std::cout << "Overall Performance:\n";
        std::cout << "  Total computation time: " << computation_time.count() / 1e6 << " ms\n";
        std::cout << "  Total execution time: " << total_time.count() / 1e6 << " ms\n";
        std::cout << "  Pipeline stages completed: " << pipeline_stages_completed << "\n";
        
        // Correctness verification
        std::cout << "Correctness Verification:\n";
        std::cout << "  Mathematical equivalence: " << (mathematical_equivalence_verified ? "VERIFIED" : "NOT VERIFIED") << "\n";
        std::cout << "  Result error vs baseline: " << std::scientific << result_correctness_error << "\n";
        
        std::cout << std::endl;
    }
};

// Baseline SPMM for correctness verification (traditional implementation)
class BaselineSPMM {
private:
    std::vector<SparseElement> matrix_a;
    std::vector<std::vector<double>> matrix_b;
    std::vector<SparseElement> result;
    std::chrono::nanoseconds execution_time;
    
public:
    // Set input matrices
    void set_matrices(const std::vector<SparseElement>& a, 
                     const std::vector<std::vector<double>>& b) {
        matrix_a = a;
        matrix_b = b;
    }
    
    // Execute traditional SPMM (for correctness comparison)
    std::vector<SparseElement> execute_baseline() {
        auto start_time = std::chrono::high_resolution_clock::now();
        
        result.clear();
        
        // Traditional sparse-dense matrix multiplication
        // For each non-zero in sparse matrix A
        for (const auto& a_elem : matrix_a) {
            uint32_t row = a_elem.row;
            uint32_t k = a_elem.col;
            double a_val = a_elem.value;
            
            // Multiply with entire row k of dense matrix B
            if (k < matrix_b.size()) {
                for (uint32_t col = 0; col < matrix_b[k].size(); col++) {
                    double b_val = matrix_b[k][col];
                    double product = a_val * b_val;
                    
                    if (product != 0.0) {
                        result.emplace_back(row, col, product);
                    }
                }
            }
        }
        
        // Accumulate elements with same coordinates
        std::sort(result.begin(), result.end());
        
        std::vector<SparseElement> accumulated_result;
        for (size_t i = 0; i < result.size(); i++) {
            SparseElement current = result[i];
            
            // Accumulate same-coordinate elements
            while (i + 1 < result.size() && result[i + 1] == current) {
                current.value += result[i + 1].value;
                i++;
            }
            
            if (current.value != 0.0) {
                accumulated_result.push_back(current);
            }
        }
        
        auto end_time = std::chrono::high_resolution_clock::now();
        execution_time = std::chrono::duration_cast<std::chrono::nanoseconds>(end_time - start_time);
        
        std::cout << "Baseline SPMM: " << accumulated_result.size() << " results in " 
                  << execution_time.count() / 1e6 << " ms\n";
        
        return accumulated_result;
    }
    
    // Get timing for comparison
    std::chrono::nanoseconds get_execution_time() const {
        return execution_time;
    }
};

#endif // CPU_SPMM_CORE_HPP
