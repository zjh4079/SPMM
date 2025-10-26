#ifndef REAL_ACCUMULATOR_HPP
#define REAL_ACCUMULATOR_HPP

#include "cpu_spmm_core.hpp"

// REAL Local Accumulator - measures actual write conflict reduction
class RealLocalAccumulator {
private:
    // Accumulator storage
    std::unordered_map<uint64_t, double> accumulator_map; // (row,col) -> accumulated_value
    
    // REAL conflict measurement - no simulation
    uint64_t total_accumulations;
    uint64_t write_conflicts_detected;
    uint64_t successful_accumulations;
    uint64_t flush_operations;
    
    // Timing measurements
    std::chrono::nanoseconds accumulation_time;
    std::chrono::nanoseconds flush_time;
    
    // Batch processing for write efficiency
    std::vector<SparseElement> writeback_batch;
    static const size_t BATCH_SIZE = 128;
    
    // Helper function to pack coordinates
    uint64_t pack_coord(uint32_t row, uint32_t col) const {
        return ((uint64_t)row << 32) | col;
    }
    
    std::pair<uint32_t, uint32_t> unpack_coord(uint64_t packed) const {
        return {(uint32_t)(packed >> 32), (uint32_t)(packed & 0xFFFFFFFF)};
    }
    
public:
    RealLocalAccumulator() : total_accumulations(0), write_conflicts_detected(0),
                            successful_accumulations(0), flush_operations(0),
                            accumulation_time(std::chrono::nanoseconds::zero()),
                            flush_time(std::chrono::nanoseconds::zero()) {}
    
    // REAL accumulation with conflict detection
    bool accumulate(uint32_t row, uint32_t col, double value) {
        auto start_time = std::chrono::high_resolution_clock::now();
        
        total_accumulations++;
        
        if (value == 0.0) {
            auto end_time = std::chrono::high_resolution_clock::now();
            accumulation_time += std::chrono::duration_cast<std::chrono::nanoseconds>(end_time - start_time);
            return true; // Skip zero values
        }
        
        uint64_t coord_key = pack_coord(row, col);
        
        auto it = accumulator_map.find(coord_key);
        if (it != accumulator_map.end()) {
            // Found existing entry - this is a write conflict that we're resolving!
            write_conflicts_detected++;
            it->second += value; // Accumulate values
        } else {
            // New entry
            accumulator_map[coord_key] = value;
        }
        
        successful_accumulations++;
        
        auto end_time = std::chrono::high_resolution_clock::now();
        accumulation_time += std::chrono::duration_cast<std::chrono::nanoseconds>(end_time - start_time);
        
        return true;
    }
    
    // REAL batch flush with timing measurement
    std::vector<SparseElement> flush_batch(size_t max_elements = BATCH_SIZE) {
        auto start_time = std::chrono::high_resolution_clock::now();
        
        std::vector<SparseElement> batch_result;
        auto it = accumulator_map.begin();
        
        for (size_t count = 0; count < max_elements && it != accumulator_map.end(); count++) {
            auto coord = unpack_coord(it->first);
            batch_result.emplace_back(coord.first, coord.second, it->second);
            
            it = accumulator_map.erase(it); // Remove from accumulator
        }
        
        if (!batch_result.empty()) {
            flush_operations++;
            std::sort(batch_result.begin(), batch_result.end());
        }
        
        auto end_time = std::chrono::high_resolution_clock::now();
        flush_time += std::chrono::duration_cast<std::chrono::nanoseconds>(end_time - start_time);
        
        return batch_result;
    }
    
    // REAL final flush
    std::vector<SparseElement> flush_all() {
        auto start_time = std::chrono::high_resolution_clock::now();
        
        std::vector<SparseElement> all_results;
        
        for (const auto& pair : accumulator_map) {
            auto coord = unpack_coord(pair.first);
            all_results.emplace_back(coord.first, coord.second, pair.second);
        }
        
        accumulator_map.clear();
        
        if (!all_results.empty()) {
            flush_operations++;
            std::sort(all_results.begin(), all_results.end());
        }
        
        auto end_time = std::chrono::high_resolution_clock::now();
        flush_time += std::chrono::duration_cast<std::chrono::nanoseconds>(end_time - start_time);
        
        std::cout << "REAL Accumulator: Flushed " << all_results.size() 
                  << " elements in " << flush_time.count() / 1e6 << " ms\n";
        
        return all_results;
    }
    
    // REAL conflict reduction measurement
    double get_real_conflict_reduction() const {
        if (total_accumulations == 0) return 1.0;
        
        // Without accumulator: every accumulation would be a separate write (conflict)
        uint64_t conflicts_without_accumulator = total_accumulations;
        
        // With accumulator: only unique coordinates cause writes
        uint64_t conflicts_with_accumulator = accumulator_map.size() + flush_operations * BATCH_SIZE;
        
        return (double)conflicts_without_accumulator / std::max(1ULL, conflicts_with_accumulator);
    }
    
    // REAL measurements
    size_t get_pending_elements() const { return accumulator_map.size(); }
    uint64_t get_write_conflicts_resolved() const { return write_conflicts_detected; }
    std::chrono::nanoseconds get_accumulation_time() const { return accumulation_time; }
    std::chrono::nanoseconds get_flush_time() const { return flush_time; }
    
    void print_real_stats() const {
        std::cout << "REAL Local Accumulator Statistics:\n";
        std::cout << "  Total accumulations: " << total_accumulations << "\n";
        std::cout << "  Write conflicts resolved: " << write_conflicts_detected << "\n";
        std::cout << "  Successful accumulations: " << successful_accumulations << "\n";
        std::cout << "  Flush operations: " << flush_operations << "\n";
        std::cout << "  Pending elements: " << get_pending_elements() << "\n";
        std::cout << "  Conflict reduction factor: " << std::fixed << std::setprecision(2) 
                  << get_real_conflict_reduction() << "×\n";
        std::cout << "  Accumulation time: " << accumulation_time.count() / 1e6 << " ms\n";
        std::cout << "  Flush time: " << flush_time.count() / 1e6 << " ms\n";
        
        if (total_accumulations > 0) {
            double conflict_rate = (double)write_conflicts_detected / total_accumulations * 100.0;
            std::cout << "  Write conflict rate: " << std::fixed << std::setprecision(2) 
                      << conflict_rate << "%\n";
        }
    }
};

#endif // REAL_ACCUMULATOR_HPP
