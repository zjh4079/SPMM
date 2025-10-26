#ifndef SPARCH_SIMULATOR_HPP
#define SPARCH_SIMULATOR_HPP

#include <vector>
#include <iostream>
#include <memory>
#include <cstdint>
#include <string>
#include <algorithm>

// Basic SpArch Configuration
namespace SpArchConfig {
    constexpr int MULTIPLIER_GROUPS = 2;
    constexpr int MULTIPLIERS_PER_GROUP = 8;
    constexpr int MATA_LOOKAHEAD_BUFFER = 1024;
    constexpr int PARTIAL_MATRIX_WRITER_FIFO = 2048;
    constexpr int MAX_MERGE_ARRAYS = 64;
    constexpr int ARRAY_MERGER_SIZE = 16;
    constexpr int TOP_LEVEL_SIZE = 4;
    constexpr int LOW_LEVEL_SIZE = 4;
    constexpr int MERGE_TREE_LAYERS = 6;
    constexpr int HBM_BANDWIDTH_GB_PER_S = 8;
    constexpr int MATB_BUFFER_LINES = 1024;
    constexpr int MATB_ELEMENTS_PER_LINE = 48;
    constexpr int MATB_BYTES_PER_ELEMENT = 8;
    constexpr int MATB_FETCHERS = 16;
}

// Sparse Element definition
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

// Simple FIFO template
template<typename T>
class PipelineFIFO {
private:
    std::vector<T> buffer;
    size_t capacity;
    size_t head, tail, current_size;
    
public:
    PipelineFIFO(size_t cap) : capacity(cap), head(0), tail(0), current_size(0) {
        buffer.resize(capacity);
    }
    
    bool push(const T& item) {
        if (full()) return false;
        buffer[tail] = item;
        tail = (tail + 1) % capacity;
        current_size++;
        return true;
    }
    
    bool pop(T& item) {
        if (empty()) return false;
        item = buffer[head];
        head = (head + 1) % capacity;
        current_size--;
        return true;
    }
    
    bool empty() const { return current_size == 0; }
    bool full() const { return current_size == capacity; }
    size_t get_size() const { return current_size; }
    size_t size() const { return current_size; }  // Public size method
    void clear() { head = tail = current_size = 0; }
};

// Base SpArch Module
class SpArchModule {
protected:
    std::string module_name;
    uint64_t cycle_count;
    
public:
    SpArchModule(const std::string& name) : module_name(name), cycle_count(0) {}
    virtual ~SpArchModule() = default;
    
    virtual void clock_update() = 0;
    virtual void clock_apply() = 0; 
    virtual void reset() = 0;
    
    virtual void print_stats() const {
        std::cout << module_name << " - Cycles: " << cycle_count << std::endl;
    }
    
    uint64_t get_cycle_count() const { return cycle_count; }
    const std::string& get_name() const { return module_name; }
};

// Performance Counters
struct PerformanceCounters {
    uint64_t total_cycles;
    uint64_t dram_reads;
    uint64_t dram_writes;
    uint64_t multiply_operations;
    uint64_t merge_operations;
    uint64_t cache_hits;
    uint64_t cache_misses;
    
    PerformanceCounters() { reset(); }
    
    void reset() {
        total_cycles = 0;
        dram_reads = 0;
        dram_writes = 0;
        multiply_operations = 0;
        merge_operations = 0;
        cache_hits = 0;
        cache_misses = 0;
    }
    
    void print() const {
        std::cout << "=== Performance Counters ===" << std::endl;
        std::cout << "Total Cycles: " << total_cycles << std::endl;
        std::cout << "DRAM Reads: " << dram_reads << std::endl;
        std::cout << "DRAM Writes: " << dram_writes << std::endl;
        std::cout << "Multiply Operations: " << multiply_operations << std::endl;
        std::cout << "Merge Operations: " << merge_operations << std::endl;
        std::cout << "Cache Hits: " << cache_hits << std::endl;
        std::cout << "Cache Misses: " << cache_misses << std::endl;
        std::cout << "Cache Hit Rate: " << 
            (cache_hits + cache_misses > 0 ? 
             (double)cache_hits / (cache_hits + cache_misses) * 100.0 : 0.0) << "%" << std::endl;
    }
};

// Simple Sparse Matrix
class SparseMatrix {
public:
    uint32_t rows, cols;
    std::vector<SparseElement> elements;
    
    SparseMatrix(uint32_t r = 0, uint32_t c = 0) : rows(r), cols(c) {}
    
    size_t nnz() const { return elements.size(); }
    
    // Add missing methods
    void add_element(uint32_t row, uint32_t col, double value) {
        if (value != 0.0) {
            elements.emplace_back(row, col, value);
            rows = std::max(rows, row + 1);
            cols = std::max(cols, col + 1);
        }
    }
    
    void sort_elements() {
        std::sort(elements.begin(), elements.end());
    }
    
    void to_csr(std::vector<double>& values, 
                std::vector<uint32_t>& col_indices, 
                std::vector<uint32_t>& row_ptr) const {
        // Simple CSR conversion
        values.clear();
        col_indices.clear();
        row_ptr.clear();
        row_ptr.resize(rows + 1, 0);
        
        auto sorted_elements = elements;
        std::sort(sorted_elements.begin(), sorted_elements.end());
        
        for (const auto& elem : sorted_elements) {
            values.push_back(elem.value);
            col_indices.push_back(elem.col);
            for (uint32_t r = elem.row + 1; r <= rows; r++) {
                row_ptr[r]++;
            }
        }
    }
};

#endif // SPARCH_SIMULATOR_HPP
