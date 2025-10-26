#ifndef OUTERSPACE_SIMULATOR_HPP
#define OUTERSPACE_SIMULATOR_HPP

#include <vector>
#include <queue>
#include <unordered_map>
#include <memory>
#include <cstdint>
#include <iostream>
#include <algorithm>
#include <atomic>

// Forward declarations
class OuterSpaceModule;
class ProcessingElement;
class ProcessingTile;
class ReconfigurableCache;
class CrossbarNetwork;
class OuterSpaceSystem;

// Configuration constants from Table 2 in the OuterSPACE paper
namespace OuterSpaceConfig {
    constexpr int PE_CLOCK_FREQ_GHZ = 1.5;         // 1.5 GHz PE clock speed
    constexpr int OUTSTANDING_REQUESTS = 64;        // 64-entry outstanding requests queue per PE
    constexpr int PE_SCRATCHPAD_SIZE = 1024;       // 1 kB scratchpad memory per PE
    
    constexpr int PES_PER_TILE = 16;                // 16 PEs per processing tile
    constexpr int TOTAL_TILES = 16;                 // 16 processing tiles
    constexpr int TOTAL_PES = TOTAL_TILES * PES_PER_TILE; // 256 PEs total
    
    // Cache configuration (multiply phase)
    constexpr int L0_CACHE_SIZE_KB = 4;             // 4 kB L0 cache
    constexpr int L0_CACHE_WAYS = 4;                // 4-way set-associative
    constexpr int L0_CACHE_PORTS = 16;              // 16-ported
    constexpr int L0_CACHE_MSHRS = 16;              // 16 MSHRs
    constexpr int L0_CACHE_BLOCK_SIZE = 64;         // 64 B blocks
    
    constexpr int L1_CACHE_SIZE_KB = 4;             // 4 kB L1 cache
    constexpr int L1_CACHE_WAYS = 2;                // 2-way set-associative
    constexpr int L1_CACHE_PORTS = 16;              // 16-ported
    constexpr int L1_CACHE_MSHRS = 32;              // 32 MSHRs
    constexpr int L1_CACHE_BLOCK_SIZE = 64;         // 64 B blocks
    
    // Cache configuration (merge phase)
    constexpr int MERGE_L0_CACHE_SIZE_KB = 2;       // 2 kB cache
    constexpr int MERGE_SCRATCHPAD_SIZE_KB = 2;     // 2 kB scratchpad per active PE-pair
    constexpr int MERGE_ACTIVE_PES_PER_TILE = 8;    // Only 8 PEs active during merge
    
    // Crossbar configuration
    constexpr int L0_CROSSBAR_SIZE = 16;            // 16×16 crossbar within L0 cache
    constexpr int TILE_CROSSBAR_SIZE = 4;           // 4×4 crossbar at tile level
    
    // HBM configuration
    constexpr int HBM_CHANNELS = 16;                // 16 64-bit pseudo-channels
    constexpr int HBM_BANDWIDTH_MB_PER_S = 8000;   // 8000 MB/s per channel
    constexpr int HBM_TOTAL_BANDWIDTH = HBM_CHANNELS * HBM_BANDWIDTH_MB_PER_S; // 128 GB/s
    constexpr int HBM_ACCESS_LATENCY_NS_MIN = 80;   // 80 ns minimum
    constexpr int HBM_ACCESS_LATENCY_NS_MAX = 150;  // 150 ns maximum
    
    // Technology parameters
    constexpr int TECHNOLOGY_NM = 32;               // 32nm technology
    constexpr double TOTAL_AREA_MM2 = 87.0;        // 87 mm²
    constexpr double TOTAL_POWER_W = 24.0;         // 24W
    constexpr double TARGET_PERFORMANCE_GFLOPS = 2.9; // 2.9 GFLOPS average
}

// Sparse matrix element structure
struct SparseElement {
    uint32_t row;
    uint32_t col;
    double value;
    
    SparseElement() : row(0), col(0), value(0.0) {}
    SparseElement(uint32_t r, uint32_t c, double v) : row(r), col(c), value(v) {}
    
    bool operator<(const SparseElement& other) const {
        if (row != other.row) return row < other.row;
        return col < other.col;
    }
    
    bool operator==(const SparseElement& other) const {
        return row == other.row && col == other.col;
    }
};

// Compressed Row (CR) format - OuterSPACE's preferred format
class CompressedRowMatrix {
public:
    std::vector<std::vector<std::pair<uint32_t, double>>> rows; // row[i] = [(col, val), ...]
    uint32_t num_rows, num_cols;
    size_t total_nnz;
    
    CompressedRowMatrix(uint32_t rows = 0, uint32_t cols = 0) 
        : num_rows(rows), num_cols(cols), total_nnz(0) {
        if (rows > 0) {
            this->rows.resize(rows);
        }
    }
    
    void add_element(uint32_t row, uint32_t col, double value) {
        if (row >= rows.size()) {
            rows.resize(row + 1);
        }
        rows[row].emplace_back(col, value);
        total_nnz++;
    }
    
    void sort_rows() {
        for (auto& row : rows) {
            std::sort(row.begin(), row.end());
        }
    }
    
    size_t nnz() const { return total_nnz; }
    
    // Get row data for outer product computation
    std::vector<std::pair<uint32_t, double>> get_row(uint32_t row_idx) const {
        if (row_idx < rows.size()) {
            return rows[row_idx];
        }
        return {};
    }
    
    // Convert from general sparse matrix
    static CompressedRowMatrix from_sparse_elements(const std::vector<SparseElement>& elements,
                                                   uint32_t rows, uint32_t cols) {
        CompressedRowMatrix matrix(rows, cols);
        
        for (const auto& elem : elements) {
            if (elem.value != 0.0) {
                matrix.add_element(elem.row, elem.col, elem.value);
            }
        }
        
        matrix.sort_rows();
        return matrix;
    }
};

// Compressed Column (CC) format - complementary format
class CompressedColumnMatrix {
public:
    std::vector<std::vector<std::pair<uint32_t, double>>> cols; // col[i] = [(row, val), ...]
    uint32_t num_rows, num_cols;
    size_t total_nnz;
    
    CompressedColumnMatrix(uint32_t rows = 0, uint32_t cols = 0) 
        : num_rows(rows), num_cols(cols), total_nnz(0) {
        if (cols > 0) {
            this->cols.resize(cols);
        }
    }
    
    void add_element(uint32_t row, uint32_t col, double value) {
        if (col >= cols.size()) {
            cols.resize(col + 1);
        }
        cols[col].emplace_back(row, value);
        total_nnz++;
    }
    
    void sort_cols() {
        for (auto& col : cols) {
            std::sort(col.begin(), col.end());
        }
    }
    
    size_t nnz() const { return total_nnz; }
    
    // Get column data for outer product computation
    std::vector<std::pair<uint32_t, double>> get_column(uint32_t col_idx) const {
        if (col_idx < cols.size()) {
            return cols[col_idx];
        }
        return {};
    }
    
    // Convert from CR format
    static CompressedColumnMatrix from_cr_matrix(const CompressedRowMatrix& cr_matrix) {
        CompressedColumnMatrix cc_matrix(cr_matrix.num_rows, cr_matrix.num_cols);
        
        for (uint32_t row = 0; row < cr_matrix.rows.size(); row++) {
            for (const auto& elem : cr_matrix.rows[row]) {
                cc_matrix.add_element(row, elem.first, elem.second);
            }
        }
        
        cc_matrix.sort_cols();
        return cc_matrix;
    }
};

// Partial product matrix for outer product computation
struct PartialProductMatrix {
    uint32_t column_a_idx;    // Which column of A
    uint32_t row_b_idx;       // Which row of B
    std::vector<SparseElement> elements;
    bool is_ready;            // Ready for merge phase
    
    PartialProductMatrix(uint32_t col_a = 0, uint32_t row_b = 0) 
        : column_a_idx(col_a), row_b_idx(row_b), is_ready(false) {}
        
    void add_result(uint32_t row, uint32_t col, double value) {
        if (value != 0.0) {
            elements.emplace_back(row, col, value);
        }
    }
    
    void sort_elements() {
        std::sort(elements.begin(), elements.end());
        is_ready = true;
    }
    
    size_t nnz() const { return elements.size(); }
};

// Work queue entry for PE instruction queue
struct WorkQueueEntry {
    enum class OpType {
        MULTIPLY,           // Multiply operation
        LOAD_COLUMN,        // Load column from matrix A
        LOAD_ROW,          // Load row from matrix B
        STORE_PARTIAL,     // Store partial product
        MERGE_PARTIALS,    // Merge partial products
        SYNC              // Synchronization point
    } operation;
    
    uint32_t operand1, operand2;  // Operation parameters
    uint64_t address;             // Memory address if needed
    bool completed;
    
    WorkQueueEntry() : operation(OpType::SYNC), operand1(0), operand2(0), address(0), completed(false) {}
    
    WorkQueueEntry(OpType op, uint32_t op1 = 0, uint32_t op2 = 0, uint64_t addr = 0)
        : operation(op), operand1(op1), operand2(op2), address(addr), completed(false) {}
};

// Base class for all OuterSPACE modules
class OuterSpaceModule {
public:
    OuterSpaceModule(const std::string& name) : module_name(name), cycle_count(0) {}
    virtual ~OuterSpaceModule() = default;
    
    // Clock update method: updates internal state each cycle
    virtual void clock_update() = 0;
    
    // Clock apply method: simulates registers to ensure correct signal updates
    virtual void clock_apply() = 0;
    
    // Reset module to initial state
    virtual void reset() = 0;
    
    // Get module statistics
    virtual void print_stats() const {
        std::cout << module_name << " - Cycles: " << cycle_count << std::endl;
    }
    
protected:
    std::string module_name;
    uint64_t cycle_count;
};

// Performance counters for OuterSPACE system
struct OuterSpacePerformanceCounters {
    uint64_t total_cycles;
    uint64_t multiply_operations;
    uint64_t merge_operations;
    uint64_t hbm_reads;
    uint64_t hbm_writes;
    uint64_t l0_cache_hits;
    uint64_t l0_cache_misses;
    uint64_t l1_cache_hits;
    uint64_t l1_cache_misses;
    uint64_t crossbar_transfers;
    uint64_t pe_active_cycles;
    uint64_t pe_stall_cycles;
    uint64_t dynamic_allocations;
    
    // Multiply phase specific
    uint64_t multiply_phase_cycles;
    double multiply_bandwidth_utilization;
    
    // Merge phase specific  
    uint64_t merge_phase_cycles;
    double merge_bandwidth_utilization;
    
    OuterSpacePerformanceCounters() { reset(); }
    
    void reset() {
        total_cycles = 0;
        multiply_operations = 0;
        merge_operations = 0;
        hbm_reads = 0;
        hbm_writes = 0;
        l0_cache_hits = 0;
        l0_cache_misses = 0;
        l1_cache_hits = 0;
        l1_cache_misses = 0;
        crossbar_transfers = 0;
        pe_active_cycles = 0;
        pe_stall_cycles = 0;
        dynamic_allocations = 0;
        multiply_phase_cycles = 0;
        multiply_bandwidth_utilization = 0.0;
        merge_phase_cycles = 0;
        merge_bandwidth_utilization = 0.0;
    }
    
    void print() const {
        std::cout << "=== OuterSPACE Performance Counters ===" << std::endl;
        std::cout << "Total Cycles: " << total_cycles << std::endl;
        std::cout << "Multiply Operations: " << multiply_operations << std::endl;
        std::cout << "Merge Operations: " << merge_operations << std::endl;
        std::cout << "HBM Reads: " << hbm_reads << std::endl;
        std::cout << "HBM Writes: " << hbm_writes << std::endl;
        std::cout << "L0 Cache Hits: " << l0_cache_hits << std::endl;
        std::cout << "L0 Cache Misses: " << l0_cache_misses << std::endl;
        std::cout << "L1 Cache Hits: " << l1_cache_hits << std::endl;
        std::cout << "L1 Cache Misses: " << l1_cache_misses << std::endl;
        std::cout << "Crossbar Transfers: " << crossbar_transfers << std::endl;
        std::cout << "PE Active Cycles: " << pe_active_cycles << std::endl;
        std::cout << "PE Stall Cycles: " << pe_stall_cycles << std::endl;
        std::cout << "Dynamic Allocations: " << dynamic_allocations << std::endl;
        
        if (total_cycles > 0) {
            double pe_utilization = (double)pe_active_cycles / (total_cycles * OuterSpaceConfig::TOTAL_PES) * 100.0;
            double compute_performance = (double)multiply_operations / total_cycles;
            
            std::cout << "PE Utilization: " << pe_utilization << "%" << std::endl;
            std::cout << "Compute Performance: " << compute_performance << " multiply-ops/cycle" << std::endl;
            std::cout << "Total GFLOPS: " << (compute_performance * OuterSpaceConfig::PE_CLOCK_FREQ_GHZ / 1000.0) << std::endl;
        }
        
        // Phase-specific statistics
        if (multiply_phase_cycles > 0) {
            std::cout << "Multiply Phase Cycles: " << multiply_phase_cycles 
                      << " (Bandwidth: " << multiply_bandwidth_utilization << "%)" << std::endl;
        }
        
        if (merge_phase_cycles > 0) {
            std::cout << "Merge Phase Cycles: " << merge_phase_cycles 
                      << " (Bandwidth: " << merge_bandwidth_utilization << "%)" << std::endl;
        }
    }
};

// Outstanding request entry for memory operations
struct OutstandingRequest {
    uint64_t address;
    bool is_read;
    std::vector<double> data;
    int latency_remaining;
    int pe_id;
    uint64_t request_id;
    
    OutstandingRequest(uint64_t addr, bool read, int latency, int pe, uint64_t id)
        : address(addr), is_read(read), latency_remaining(latency), pe_id(pe), request_id(id) {}
};

// FIFO queue for pipeline stages
template<typename T>
class PipelineFIFO {
private:
    std::queue<T> buffer;
    size_t max_size;
    
public:
    PipelineFIFO(size_t size) : max_size(size) {}
    
    bool push(const T& item) {
        if (buffer.size() < max_size) {
            buffer.push(item);
            return true;
        }
        return false;
    }
    
    bool pop(T& item) {
        if (!buffer.empty()) {
            item = buffer.front();
            buffer.pop();
            return true;
        }
        return false;
    }
    
    bool empty() const { return buffer.empty(); }
    bool full() const { return buffer.size() >= max_size; }
    size_t size() const { return buffer.size(); }
    size_t capacity() const { return max_size; }
    
    void clear() {
        while (!buffer.empty()) {
            buffer.pop();
        }
    }
};

#endif // OUTERSPACE_SIMULATOR_HPP
