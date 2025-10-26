#ifndef SPARCH_SYSTEM_HPP
#define SPARCH_SYSTEM_HPP

#include <iostream>
#include <iomanip>
#include <vector>
#include <cstdint>
#include "sparch_simulator.hpp"
#include "comparator_array.hpp"
#include "merge_tree.hpp"
#include "matrix_condensing.hpp"
#include "huffman_scheduler.hpp"
#include "row_prefetcher.hpp"

// Multiplier Array for outer product computation
class MultiplierArray : public SpArchModule {
private:
    // Multiplier groups configuration
    static constexpr int NUM_GROUPS = SpArchConfig::MULTIPLIER_GROUPS;
    static constexpr int MULTIPLIERS_PER_GROUP = SpArchConfig::MULTIPLIERS_PER_GROUP;
    static constexpr int TOTAL_MULTIPLIERS = NUM_GROUPS * MULTIPLIERS_PER_GROUP;
    
    // Input FIFOs for operands
    PipelineFIFO<SparseElement> mata_elements;
    PipelineFIFO<std::vector<double>> matb_rows;
    
    // Output FIFO for partial results
    PipelineFIFO<SparseElement> partial_results;
    
    // Processing state
    bool processing;
    std::vector<SparseElement> current_mata_batch;
    std::vector<std::vector<double>> current_matb_batch;
    
    // Performance counters
    uint64_t multiply_operations;
    
public:
    MultiplierArray() : SpArchModule("MultiplierArray"),
                       mata_elements(1024), matb_rows(64), partial_results(2048),
                       processing(false), multiply_operations(0) {
        reset();
    }
    
    // Push MatA elements for processing
    bool push_mata_elements(const std::vector<SparseElement>& elements) {
        for (const auto& elem : elements) {
            if (!mata_elements.push(elem)) {
                return false;
            }
        }
        return true;
    }
    
    // Push MatB row data
    bool push_matb_row(const std::vector<double>& row_data) {
        return matb_rows.push(row_data);
    }
    
    // Get partial matrix results
    bool get_partial_results(std::vector<SparseElement>& results) {
        results.clear();
        SparseElement element;
        while (partial_results.pop(element)) {
            results.push_back(element);
        }
        return !results.empty();
    }
    
    bool has_results() const { return !partial_results.empty(); }
    bool can_accept_mata() const { return !mata_elements.full(); }
    bool can_accept_matb() const { return !matb_rows.full(); }
    
    void clock_update() override {
        cycle_count++;
        
        if (!processing) {
            // Try to start new computation
            start_multiplication();
        } else {
            // Complete ongoing multiplication
            complete_multiplication();
        }
        
        // Performance monitoring (reduced debug output)
        static uint64_t debug_cycle = 0;
        if (debug_cycle++ == 1 || debug_cycle == 50 || debug_cycle == 100) {
            std::cout << "Cycle " << debug_cycle 
                      << ": MultiplierArray working (results=" << partial_results.size() << ")" << std::endl;
        }
    }
    
    void clock_apply() override {
        // Apply pipeline registers
    }
    
    void reset() override {
        mata_elements.clear();
        matb_rows.clear();
        partial_results.clear();
        current_mata_batch.clear();
        current_matb_batch.clear();
        processing = false;
        multiply_operations = 0;
        cycle_count = 0;
    }
    
    void print_stats() const override {
        SpArchModule::print_stats();
        std::cout << "  Multiply Operations: " << multiply_operations << std::endl;
        std::cout << "  Throughput: " << 
            (cycle_count > 0 ? (double)multiply_operations / cycle_count : 0.0) << " ops/cycle" << std::endl;
    }
    
private:
    void start_multiplication() {
        // Collect batch of MatA elements
        current_mata_batch.clear();
        SparseElement mata_elem;
        while (mata_elements.pop(mata_elem) && current_mata_batch.size() < TOTAL_MULTIPLIERS) {
            current_mata_batch.push_back(mata_elem);
        }
        
        // Collect corresponding MatB rows
        current_matb_batch.clear();
        std::vector<double> matb_row;
        while (matb_rows.pop(matb_row) && current_matb_batch.size() < current_mata_batch.size()) {
            current_matb_batch.push_back(matb_row);
        }
        
        if (!current_mata_batch.empty() && !current_matb_batch.empty()) {
            processing = true;
        }
    }
    
    void complete_multiplication() {
        // Perform outer product multiplication
        size_t num_operations = std::min(current_mata_batch.size(), current_matb_batch.size());
        
        for (size_t i = 0; i < num_operations; i++) {
            const SparseElement& mata_elem = current_mata_batch[i];
            const std::vector<double>& matb_row = current_matb_batch[i];
            
            // Outer product: mata_elem * matb_row
            uint32_t mata_row = mata_elem.row;
            uint32_t mata_col = mata_elem.col; // Original column index
            double mata_val = mata_elem.value;
            
            for (size_t col = 0; col < matb_row.size(); col++) {
                double result_val = mata_val * matb_row[col];
                if (result_val != 0.0) {
                    SparseElement result(mata_row, col, result_val);
                    partial_results.push(result);
                }
            }
            
            multiply_operations++;
        }
        
        processing = false;
        current_mata_batch.clear();
        current_matb_batch.clear();
    }
};

// MatA Column Fetcher
class MatAColumnFetcher : public SpArchModule {
private:
    MatrixCondenser* matrix_condenser;
    DataLoader* data_loader;
    
    // Look-ahead buffer
    PipelineFIFO<SparseElement> lookahead_buffer;
    
    // Current fetching state
    uint32_t current_condensed_col;
    bool fetching_complete;
    
    // Distance list builder for row prefetcher
    std::vector<uint32_t> access_sequence;
    
public:
    MatAColumnFetcher() : SpArchModule("MatAColumnFetcher"),
                         matrix_condenser(nullptr), data_loader(nullptr),
                         lookahead_buffer(SpArchConfig::MATA_LOOKAHEAD_BUFFER),
                         current_condensed_col(0), fetching_complete(false) {
        reset();
    }
    
    void set_matrix_condenser(MatrixCondenser* condenser) {
        matrix_condenser = condenser;
    }
    
    void set_data_loader(DataLoader* loader) {
        data_loader = loader;
    }
    
    // Get elements for multiplier array
    bool get_elements(std::vector<SparseElement>& elements) {
        elements.clear();
        SparseElement element;
        
        // Try to get elements from lookahead buffer
        int max_elements = 16; // Process smaller batches for better pipelining
        while (lookahead_buffer.pop(element) && elements.size() < max_elements) {
            elements.push_back(element);
        }
        
        // If buffer is empty but we haven't finished, try to fetch more data
        if (elements.empty() && !fetching_complete && matrix_condenser) {
            // Force a fetch cycle to populate the buffer
            std::vector<SparseElement> column_data;
            if (matrix_condenser->load_condensed_column(current_condensed_col, column_data)) {
                for (const auto& elem : column_data) {
                    access_sequence.push_back(elem.col);
                    lookahead_buffer.push(elem);
                    if (elements.size() < max_elements) {
                        elements.push_back(elem);
                    }
                }
                current_condensed_col++;
            } else {
                fetching_complete = true;
            }
        }
        
        return !elements.empty();
    }
    
    // Get predicted access sequence for row prefetcher
    std::vector<uint32_t> get_access_sequence() const {
        return access_sequence;
    }
    
    bool is_complete() const { return fetching_complete; }
    
    void clock_update() override {
        cycle_count++;
        
        if (matrix_condenser && !fetching_complete) {
            // Fetch next condensed column
            std::vector<SparseElement> column_data;
            if (matrix_condenser->load_condensed_column(current_condensed_col, column_data)) {
                
                // Build access sequence for prefetcher
                for (const auto& elem : column_data) {
                    access_sequence.push_back(elem.col); // Original column becomes required row
                    lookahead_buffer.push(elem);
                }
                
                current_condensed_col++;
            } else {
                fetching_complete = true;
            }
        }
    }
    
    // Start fetching process
    bool start_fetching() {
        if (matrix_condenser) {
            current_condensed_col = 0;
            fetching_complete = false;
            return true;
        }
        return false;
    }
    
    void clock_apply() override {
        // Apply pipeline registers
    }
    
    void reset() override {
        lookahead_buffer.clear();
        access_sequence.clear();
        current_condensed_col = 0;
        fetching_complete = false;
        cycle_count = 0;
    }
};

// Partial Matrix Writer
class PartialMatrixWriter : public SpArchModule {
private:
    PipelineFIFO<SparseElement> output_fifo;
    
    // CSR conversion state
    struct CSRConverter {
        std::vector<SparseElement> elements;
        bool is_final_result;
        bool conversion_ready;
        
        CSRConverter() : is_final_result(false), conversion_ready(false) {}
    } csr_converter;
    
    // DRAM write interface
    uint64_t dram_writes;
    uint64_t elements_written;
    
public:
    PartialMatrixWriter() : SpArchModule("PartialMatrixWriter"),
                           output_fifo(SpArchConfig::PARTIAL_MATRIX_WRITER_FIFO),
                           dram_writes(0), elements_written(0) {
        reset();
    }
    
    // Push partial matrix data
    bool push_partial_matrix(const std::vector<SparseElement>& matrix) {
        for (const auto& elem : matrix) {
            if (!output_fifo.push(elem)) {
                return false;
            }
        }
        return true;
    }
    
    // Mark next output as final result (for CSR conversion)
    void set_final_result_mode(bool is_final) {
        csr_converter.is_final_result = is_final;
    }
    
    void clock_update() override {
        cycle_count++;
        
        // Process output FIFO
        process_output_fifo();
        
        // Convert to CSR if needed
        if (csr_converter.conversion_ready) {
            convert_to_csr();
        }
        
        // Simulate DRAM write
        simulate_dram_write();
    }
    
    void clock_apply() override {
        // Apply pipeline registers
    }
    
    void reset() override {
        output_fifo.clear();
        csr_converter.elements.clear();
        csr_converter.is_final_result = false;
        csr_converter.conversion_ready = false;
        dram_writes = 0;
        elements_written = 0;
        cycle_count = 0;
    }
    
    void print_stats() const override {
        SpArchModule::print_stats();
        std::cout << "  DRAM Writes: " << dram_writes << std::endl;
        std::cout << "  Elements Written: " << elements_written << std::endl;
    }
    
private:
    void process_output_fifo() {
        SparseElement element;
        while (output_fifo.pop(element)) {
            csr_converter.elements.push_back(element);
            elements_written++;
        }
        
        // Check if we have enough elements to process
        if (csr_converter.elements.size() >= 1024 || output_fifo.empty()) {
            csr_converter.conversion_ready = true;
        }
    }
    
    void convert_to_csr() {
        if (csr_converter.is_final_result) {
            // Sort elements for CSR format
            std::sort(csr_converter.elements.begin(), csr_converter.elements.end());
            
            // In a complete implementation, this would generate actual CSR arrays
            // For simulation purposes, we just track the conversion
        }
        
        // Simulate write to DRAM
        dram_writes++;
        
        csr_converter.elements.clear();
        csr_converter.conversion_ready = false;
    }
    
    void simulate_dram_write() {
        // Simulate DRAM write latency and bandwidth
        // In a complete implementation, this would model actual DRAM behavior
    }
};

// Main SpArch System Integration
class SpArchSystem : public SpArchModule {
private:
    // Core components
    std::unique_ptr<MatrixCondenser> matrix_condenser;
    std::unique_ptr<DataLoader> data_loader;
    std::unique_ptr<MatAColumnFetcher> mata_fetcher;
    std::unique_ptr<MultiplierArray> multiplier_array;
    std::unique_ptr<MergeTree> merge_tree;
    std::unique_ptr<HuffmanScheduler> huffman_scheduler;
    std::unique_ptr<RowPrefetcher> row_prefetcher;
    std::unique_ptr<PartialMatrixWriter> partial_writer;
    
    // System state
    enum class ExecutionState {
        IDLE,
        LOADING_MATRICES,
        PROCESSING,
        WRITING_RESULTS,
        COMPLETE
    } current_state;
    
    // Performance tracking
    PerformanceCounters perf_counters;
    
public:
    SpArchSystem() : SpArchModule("SpArchSystem"), current_state(ExecutionState::IDLE) {
        // Initialize all components
        matrix_condenser = std::make_unique<MatrixCondenser>();
        data_loader = std::make_unique<DataLoader>(SpArchConfig::MAX_MERGE_ARRAYS);
        mata_fetcher = std::make_unique<MatAColumnFetcher>();
        multiplier_array = std::make_unique<MultiplierArray>();
        merge_tree = std::make_unique<MergeTree>();
        huffman_scheduler = std::make_unique<HuffmanScheduler>();
        row_prefetcher = std::make_unique<RowPrefetcher>();
        partial_writer = std::make_unique<PartialMatrixWriter>();
        
        // Connect components
        connect_components();
        reset();
    }
    
    // Load matrices for SpGEMM operation
    bool load_matrices(const SparseMatrix& matA, const SparseMatrix& matB) {
        if (current_state != ExecutionState::IDLE) return false;
        
        // Load MatA into condenser
        matrix_condenser->load_matrix(matA);
        
        // Prepare access sequence for row prefetcher
        // Build the access sequence based on condensed matrix
        std::vector<uint32_t> access_sequence;
        for (uint32_t col = 0; col < matrix_condenser->get_condensed_columns(); col++) {
            std::vector<SparseElement> column_data;
            if (matrix_condenser->load_condensed_column(col, column_data)) {
                for (const auto& elem : column_data) {
                    access_sequence.push_back(elem.col); // Original column becomes required row
                }
            }
        }
        row_prefetcher->set_access_sequence(access_sequence);
        
        // Store MatB for prefetcher (simplified - in real implementation would load to backing store)
        // For now, we'll simulate that MatB is available
        
        current_state = ExecutionState::LOADING_MATRICES;
        return true;
    }
    
    // Start SpGEMM computation
    bool start_computation() {
        if (current_state != ExecutionState::LOADING_MATRICES) return false;
        
        // Check if matrix condenser has data
        uint32_t condensed_cols = matrix_condenser->get_condensed_columns();
        if (condensed_cols == 0) {
            std::cout << "Warning: No condensed columns found!" << std::endl;
            return false;
        }
        
        std::cout << "Starting computation with " << condensed_cols << " condensed columns" << std::endl;
        
        // Initialize Huffman scheduler with condensed column weights
        std::vector<uint64_t> column_weights;
        for (uint32_t col = 0; col < condensed_cols; col++) {
            std::vector<SparseElement> column_data;
            if (matrix_condenser->load_condensed_column(col, column_data)) {
                column_weights.push_back(column_data.size()); // Use nnz as weight
                std::cout << "Column " << col << " has " << column_data.size() << " elements" << std::endl;
            }
        }
        huffman_scheduler->initialize(column_weights);
        
        // Start MatA fetching
        mata_fetcher->start_fetching();
        
        // Set up access sequence for row prefetcher
        auto access_seq = mata_fetcher->get_access_sequence();
        row_prefetcher->set_access_sequence(access_seq);
        
        current_state = ExecutionState::PROCESSING;
        return true;
    }
    
    // Check if computation is complete
    bool is_complete() const {
        return current_state == ExecutionState::COMPLETE;
    }
    
    // Get performance results
    PerformanceCounters get_performance_counters() const {
        return perf_counters;
    }
    
    void clock_update() override {
        cycle_count++;
        perf_counters.total_cycles = cycle_count;
        
        // Update all components
        update_all_components();
        
        // Process system state machine
        process_state_machine();
        
        // Update performance counters
        update_performance_counters();
    }
    
    void clock_apply() override {
        // Apply all component pipeline registers
        matrix_condenser->clock_apply();
        data_loader->clock_apply();
        mata_fetcher->clock_apply();
        multiplier_array->clock_apply();
        merge_tree->clock_apply();
        huffman_scheduler->clock_apply();
        row_prefetcher->clock_apply();
        partial_writer->clock_apply();
    }
    
    void reset() override {
        // Reset all components
        matrix_condenser->reset();
        data_loader->reset();
        mata_fetcher->reset();
        multiplier_array->reset();
        merge_tree->reset();
        huffman_scheduler->reset();
        row_prefetcher->reset();
        partial_writer->reset();
        
        current_state = ExecutionState::IDLE;
        perf_counters.reset();
        cycle_count = 0;
    }
    
    void print_stats() const override {
        std::cout << "\n=== SpArch System Statistics ===" << std::endl;
        SpArchModule::print_stats();
        
        std::cout << "\n--- Component Statistics ---" << std::endl;
        matrix_condenser->print_stats();
        mata_fetcher->print_stats();
        multiplier_array->print_stats();
        merge_tree->print_stats();
        huffman_scheduler->print_stats();
        row_prefetcher->print_stats();
        partial_writer->print_stats();
        
        std::cout << "\n--- Performance Summary ---" << std::endl;
        perf_counters.print();
    }
    
private:
    void connect_components() {
        // Connect data loader to matrix condenser
        data_loader->set_matrix_condenser(matrix_condenser.get());
        
        // Connect mata fetcher to matrix condenser and data loader
        mata_fetcher->set_matrix_condenser(matrix_condenser.get());
        mata_fetcher->set_data_loader(data_loader.get());
    }
    
    void update_all_components() {
        matrix_condenser->clock_update();
        data_loader->clock_update();
        mata_fetcher->clock_update();
        multiplier_array->clock_update();
        merge_tree->clock_update();
        huffman_scheduler->clock_update();
        row_prefetcher->clock_update();
        partial_writer->clock_update();
    }
    
    void process_state_machine() {
        switch (current_state) {
            case ExecutionState::LOADING_MATRICES:
                if (matrix_condenser->is_complete()) {
                    current_state = ExecutionState::PROCESSING;
                }
                break;
                
            case ExecutionState::PROCESSING:
                process_spmm_pipeline();
                break;
                
            case ExecutionState::WRITING_RESULTS:
                if (!merge_tree->has_output()) {
                    current_state = ExecutionState::COMPLETE;
                }
                break;
                
            default:
                break;
        }
    }
    
    void process_spmm_pipeline() {
        // Data flow through the pipeline:
        // MatA -> Multiplier -> MergeTree -> PartialWriter
        
        // Feed MatA elements to multiplier
        std::vector<SparseElement> mata_elements;
        if (mata_fetcher->get_elements(mata_elements) && !mata_elements.empty()) {
            multiplier_array->push_mata_elements(mata_elements);
            
            // Get corresponding MatB rows from prefetcher
            int matb_rows_added = 0;
            for (const auto& elem : mata_elements) {
                std::vector<double> matb_row;
                if (row_prefetcher->request_row_data(elem.col, matb_row)) {
                    multiplier_array->push_matb_row(matb_row);
                    matb_rows_added++;
                }
            }
            
            static bool first_batch = true;
            if (first_batch) {
                std::cout << "Data flow started: " << mata_elements.size() << " MatA elements, " 
                          << matb_rows_added << " MatB rows" << std::endl;
                first_batch = false;
            }
        }
        
        // Transfer results from multiplier to merge tree
        std::vector<SparseElement> partial_results;
        if (multiplier_array->get_partial_results(partial_results) && !partial_results.empty()) {
            // Count actual multiply operations more accurately
            // Each MatA element × MatB row → 48 potential results (ELEMENTS_PER_LINE)
            // So partial_results.size() / 48 ≈ number of outer products computed
            perf_counters.multiply_operations += partial_results.size() / 48;
            
            // Use multiple ports to distribute load (0, 1, 2, 3...)
            static int port_counter = 0;
            int target_port = port_counter % 4;  // Use ports 0-3 in rotation
            
            if (merge_tree->push_partial_matrix(target_port, partial_results)) {
                port_counter++;
                
                static bool first_push = true;
                if (first_push) {
                    std::cout << "Merge tree active: Using " << target_port + 1 << " parallel ports" << std::endl;
                    first_push = false;
                }
            } else {
                // Try next port on failure
                port_counter++;
            }
        }
        
        // Transfer results from merge tree to writer
        std::vector<SparseElement> merged_results;
        if (merge_tree->get_output(merged_results) && !merged_results.empty()) {
            // Update performance counter
            perf_counters.merge_operations++;
            
            partial_writer->push_partial_matrix(merged_results);
            
            static bool first_merge_output = true;
            if (first_merge_output) {
                std::cout << "Final output generation: " << merged_results.size() << " results per batch" << std::endl;
                first_merge_output = false;
            }
        }
        
        // Check if processing is complete
        // Only consider complete if we've actually processed some data
        static bool has_processed_data = false;
        if (multiplier_array->has_results() || merge_tree->has_output()) {
            has_processed_data = true;
        }
        
        if (mata_fetcher->is_complete() && !merge_tree->has_output() && has_processed_data) {
            current_state = ExecutionState::WRITING_RESULTS;
        }
    }
    
    void update_performance_counters() {
        // Collect detailed performance metrics from all components
        // Note: Multiply and merge operations are now counted in process_spmm_pipeline()
        
        // Update DRAM accesses (simplified - based on row prefetcher activity)
        if (current_state == ExecutionState::PROCESSING) {
            perf_counters.dram_reads++;
            
            // Update cache statistics from row prefetcher
            double current_hit_rate = row_prefetcher->get_hit_rate();
            if (current_hit_rate > 0) {
                perf_counters.cache_hits++;
            } else {
                perf_counters.cache_misses++;
            }
        }
        
        // Update write operations
        if (partial_writer && current_state == ExecutionState::WRITING_RESULTS) {
            perf_counters.dram_writes++;
        }
    }
};

#endif // SPARCH_SYSTEM_HPP
