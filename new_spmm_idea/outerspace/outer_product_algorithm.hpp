#ifndef OUTER_PRODUCT_ALGORITHM_HPP
#define OUTER_PRODUCT_ALGORITHM_HPP

#include "outerspace_simulator.hpp"
#include "processing_tile.hpp"

// Central Control Processor for global scheduling and coordination
class CentralControlProcessor : public OuterSpaceModule {
private:
    // Dynamic memory allocation tracking
    std::atomic<uint64_t> global_spill_pointer;
    uint64_t static_allocation_base;
    uint64_t spill_allocation_base;
    
    // Work scheduling
    struct GlobalWorkItem {
        uint32_t column_a_idx;
        uint32_t row_b_idx;
        int assigned_tile;
        bool completed;
        
        GlobalWorkItem(uint32_t col, uint32_t row) 
            : column_a_idx(col), row_b_idx(row), assigned_tile(-1), completed(false) {}
    };
    
    std::vector<GlobalWorkItem> global_work_queue;
    int next_work_index;
    
    // Matrix dimensions and statistics
    uint32_t matrix_a_cols, matrix_b_rows;
    size_t total_nnz_a, total_nnz_b;
    
    // Memory allocation parameters
    double alpha_parameter; // α parameter for static allocation
    uint64_t dynamic_allocation_requests;
    
    // Phase tracking
    enum class GlobalPhase {
        IDLE,
        MULTIPLY,
        MERGE,
        COMPLETE
    } current_phase;
    
public:
    CentralControlProcessor() : OuterSpaceModule("CentralControlProcessor"),
                               global_spill_pointer(0), static_allocation_base(0x10000000),
                               spill_allocation_base(0x20000000), next_work_index(0),
                               matrix_a_cols(0), matrix_b_rows(0), total_nnz_a(0), total_nnz_b(0),
                               alpha_parameter(2.0), dynamic_allocation_requests(0),
                               current_phase(GlobalPhase::IDLE) {
        reset();
    }
    
    // Initialize matrices and work distribution
    bool initialize_computation(const CompressedColumnMatrix& matrix_a,
                               const CompressedRowMatrix& matrix_b) {
        if (current_phase != GlobalPhase::IDLE) return false;
        
        matrix_a_cols = matrix_a.num_cols;
        matrix_b_rows = matrix_b.num_rows;
        total_nnz_a = matrix_a.nnz();
        total_nnz_b = matrix_b.nnz();
        
        // Generate work items for outer products
        global_work_queue.clear();
        
        // Each outer product: column i of A × row i of B
        uint32_t min_size = std::min(matrix_a_cols, matrix_b_rows);
        for (uint32_t i = 0; i < min_size; i++) {
            global_work_queue.emplace_back(i, i);
        }
        
        // Calculate static allocation amounts
        calculate_memory_allocation();
        
        current_phase = GlobalPhase::MULTIPLY;
        next_work_index = 0;
        
        return true;
    }
    
    // Get next work item for a tile
    bool get_next_work(int tile_id, uint32_t& col_idx, uint32_t& row_idx) {
        if (next_work_index >= (int)global_work_queue.size()) {
            return false; // No more work
        }
        
        auto& work = global_work_queue[next_work_index];
        col_idx = work.column_a_idx;
        row_idx = work.row_b_idx;
        work.assigned_tile = tile_id;
        
        next_work_index++;
        return true;
    }
    
    // Atomic memory allocation for spill-over (as described in paper)
    uint64_t allocate_spill_memory(size_t bytes_needed) {
        dynamic_allocation_requests++;
        
        // Atomic increment of global spill pointer
        uint64_t allocated_address = global_spill_pointer.fetch_add(bytes_needed);
        return spill_allocation_base + allocated_address;
    }
    
    // Report completion of outer product
    void report_work_completion(uint32_t col_idx, uint32_t row_idx, int tile_id) {
        for (auto& work : global_work_queue) {
            if (work.column_a_idx == col_idx && work.row_b_idx == row_idx && 
                work.assigned_tile == tile_id) {
                work.completed = true;
                break;
            }
        }
    }
    
    // Check if multiply phase is complete
    bool is_multiply_phase_complete() const {
        if (current_phase != GlobalPhase::MULTIPLY) return false;
        
        for (const auto& work : global_work_queue) {
            if (!work.completed) {
                return false;
            }
        }
        return true;
    }
    
    // Transition to merge phase
    bool transition_to_merge_phase() {
        if (current_phase != GlobalPhase::MULTIPLY || !is_multiply_phase_complete()) {
            return false;
        }
        
        current_phase = GlobalPhase::MERGE;
        return true;
    }
    
    // Check if entire computation is complete
    bool is_computation_complete() const {
        return current_phase == GlobalPhase::COMPLETE;
    }
    
    GlobalPhase get_phase() const { return current_phase; }
    
    uint64_t get_dynamic_allocation_count() const { return dynamic_allocation_requests; }
    
    void clock_update() override {
        cycle_count++;
        
        // CCP operates at a lower frequency, handling global coordination
        // Main work is scheduling and memory allocation
    }
    
    void clock_apply() override {
        // Apply pipeline registers
    }
    
    void reset() override {
        global_spill_pointer.store(0);
        global_work_queue.clear();
        next_work_index = 0;
        
        matrix_a_cols = matrix_b_rows = 0;
        total_nnz_a = total_nnz_b = 0;
        dynamic_allocation_requests = 0;
        current_phase = GlobalPhase::IDLE;
        cycle_count = 0;
    }
    
    void print_stats() const override {
        OuterSpaceModule::print_stats();
        std::cout << "  Matrix A Columns: " << matrix_a_cols << std::endl;
        std::cout << "  Matrix B Rows: " << matrix_b_rows << std::endl;
        std::cout << "  Total Work Items: " << global_work_queue.size() << std::endl;
        std::cout << "  Work Completed: " << next_work_index << std::endl;
        std::cout << "  Dynamic Allocations: " << dynamic_allocation_requests << std::endl;
        std::cout << "  Alpha Parameter: " << alpha_parameter << std::endl;
        
        if (global_work_queue.size() > 0) {
            double completion_rate = (double)next_work_index / global_work_queue.size() * 100.0;
            std::cout << "  Completion Rate: " << completion_rate << "%" << std::endl;
        }
    }
    
private:
    void calculate_memory_allocation() {
        // Calculate static allocation per outer product
        // α · nnz²/N elements as mentioned in paper
        if (matrix_a_cols > 0 && matrix_b_rows > 0) {
            double nnz_squared_over_n = (double)(total_nnz_a * total_nnz_b) / 
                                       std::max(matrix_a_cols, matrix_b_rows);
            
            // Static allocation per partial product
            uint64_t static_per_product = (uint64_t)(alpha_parameter * nnz_squared_over_n);
            
            // This would be used for actual memory allocation in full implementation
        }
    }
};

// Outer Product Algorithm Implementation
class OuterProductAlgorithm : public OuterSpaceModule {
public:
    // Input matrices (made public for engine access)
    CompressedColumnMatrix matrix_a_cc;  // A in CC format
    CompressedRowMatrix matrix_b_cr;     // B in CR format
    
    // Output matrix
    CompressedRowMatrix result_matrix;
    
private:
    
public:
    // Algorithm state
    enum class AlgorithmPhase {
        IDLE,
        FORMAT_CONVERSION,
        MULTIPLY,
        MERGE,
        COMPLETE
    } current_phase;
    
private:
    
    // Partial product matrices from multiply phase
    std::vector<PartialProductMatrix> partial_products;
    
    // Performance tracking
    uint64_t multiply_operations;
    uint64_t merge_operations;
    uint64_t format_conversion_cycles;
    
public:
    OuterProductAlgorithm() : OuterSpaceModule("OuterProductAlgorithm"),
                             current_phase(AlgorithmPhase::IDLE),
                             multiply_operations(0), merge_operations(0), format_conversion_cycles(0) {
        reset();
    }
    
    // Load matrices for computation (A×A operation)
    bool load_matrices(const std::vector<SparseElement>& matrix_elements,
                      uint32_t rows, uint32_t cols) {
        if (current_phase != AlgorithmPhase::IDLE) return false;
        
        // Create both CR and CC formats
        matrix_b_cr = CompressedRowMatrix::from_sparse_elements(matrix_elements, rows, cols);
        matrix_a_cc = CompressedColumnMatrix::from_cr_matrix(matrix_b_cr);
        
        current_phase = AlgorithmPhase::FORMAT_CONVERSION;
        return true;
    }
    
    // Start multiply phase
    bool start_multiply_phase() {
        if (current_phase != AlgorithmPhase::FORMAT_CONVERSION) return false;
        
        current_phase = AlgorithmPhase::MULTIPLY;
        return true;
    }
    
    // Execute outer product multiplication for specific column×row pair
    PartialProductMatrix compute_outer_product(uint32_t col_a_idx, uint32_t row_b_idx) {
        PartialProductMatrix partial(col_a_idx, row_b_idx);
        
        // Get column from A and row from B
        auto col_a = matrix_a_cc.get_column(col_a_idx);
        auto row_b = matrix_b_cr.get_row(row_b_idx);
        
        // Perform outer product: every element in col_a with every element in row_b
        for (const auto& elem_a : col_a) {
            for (const auto& elem_b : row_b) {
                uint32_t result_row = elem_a.first;  // row index from column A
                uint32_t result_col = elem_b.first;  // column index from row B
                double result_val = elem_a.second * elem_b.second;
                
                partial.add_result(result_row, result_col, result_val);
                multiply_operations++;
            }
        }
        
        partial.sort_elements();
        return partial;
    }
    
    // Add partial product matrix
    void add_partial_product(const PartialProductMatrix& partial) {
        partial_products.push_back(partial);
    }
    
    // Start merge phase
    bool start_merge_phase() {
        if (current_phase != AlgorithmPhase::MULTIPLY) return false;
        
        current_phase = AlgorithmPhase::MERGE;
        return true;
    }
    
    // Merge partial products into final result
    bool merge_partial_products() {
        if (current_phase != AlgorithmPhase::MERGE) return false;
        
        // Initialize result matrix
        result_matrix = CompressedRowMatrix(matrix_b_cr.num_rows, matrix_a_cc.num_rows);
        
        // Collect all elements from partial products
        std::vector<SparseElement> all_elements;
        
        for (const auto& partial : partial_products) {
            for (const auto& elem : partial.elements) {
                all_elements.push_back(elem);
            }
        }
        
        // Sort all elements
        std::sort(all_elements.begin(), all_elements.end());
        
        // Accumulate elements with same coordinates (merge operation)
        for (size_t i = 0; i < all_elements.size(); i++) {
            SparseElement current = all_elements[i];
            
            // Add elements with same coordinates
            while (i + 1 < all_elements.size() && all_elements[i + 1] == current) {
                current.value += all_elements[i + 1].value;
                i++;
                merge_operations++;
            }
            
            // Add to result if non-zero
            if (current.value != 0.0) {
                result_matrix.add_element(current.row, current.col, current.value);
            }
        }
        
        result_matrix.sort_rows();
        current_phase = AlgorithmPhase::COMPLETE;
        return true;
    }
    
    // Get final result matrix
    CompressedRowMatrix get_result_matrix() const {
        return result_matrix;
    }
    
    AlgorithmPhase get_phase() const { return current_phase; }
    
    size_t get_partial_count() const { return partial_products.size(); }
    
    uint64_t get_multiply_operations() const { return multiply_operations; }
    uint64_t get_merge_operations() const { return merge_operations; }
    
    void clock_update() override {
        cycle_count++;
        
        // Algorithm coordination - mostly happens at higher level
        switch (current_phase) {
            case AlgorithmPhase::FORMAT_CONVERSION:
                format_conversion_cycles++;
                if (format_conversion_cycles >= 10) { // Simulate conversion time
                    current_phase = AlgorithmPhase::MULTIPLY;
                }
                break;
                
            default:
                break;
        }
    }
    
    void clock_apply() override {
        // Apply pipeline registers
    }
    
    void reset() override {
        matrix_a_cc = CompressedColumnMatrix();
        matrix_b_cr = CompressedRowMatrix();
        result_matrix = CompressedRowMatrix();
        
        partial_products.clear();
        current_phase = AlgorithmPhase::IDLE;
        
        multiply_operations = 0;
        merge_operations = 0;
        format_conversion_cycles = 0;
        cycle_count = 0;
    }
    
    void print_stats() const override {
        OuterSpaceModule::print_stats();
        std::cout << "  Algorithm Phase: ";
        switch (current_phase) {
            case AlgorithmPhase::IDLE: std::cout << "IDLE"; break;
            case AlgorithmPhase::FORMAT_CONVERSION: std::cout << "FORMAT_CONVERSION"; break;
            case AlgorithmPhase::MULTIPLY: std::cout << "MULTIPLY"; break;
            case AlgorithmPhase::MERGE: std::cout << "MERGE"; break;
            case AlgorithmPhase::COMPLETE: std::cout << "COMPLETE"; break;
        }
        std::cout << std::endl;
        
        std::cout << "  Matrix A (CC): " << matrix_a_cc.num_rows << "×" << matrix_a_cc.num_cols 
                  << " (" << matrix_a_cc.nnz() << " nnz)" << std::endl;
        std::cout << "  Matrix B (CR): " << matrix_b_cr.num_rows << "×" << matrix_b_cr.num_cols 
                  << " (" << matrix_b_cr.nnz() << " nnz)" << std::endl;
        std::cout << "  Partial Products: " << partial_products.size() << std::endl;
        std::cout << "  Multiply Operations: " << multiply_operations << std::endl;
        std::cout << "  Merge Operations: " << merge_operations << std::endl;
        std::cout << "  Format Conversion Cycles: " << format_conversion_cycles << std::endl;
        
        if (current_phase == AlgorithmPhase::COMPLETE) {
            std::cout << "  Result Matrix: " << result_matrix.num_rows << "×" << result_matrix.num_cols
                      << " (" << result_matrix.nnz() << " nnz)" << std::endl;
        }
    }
};

// Outer Product Matrix Multiplication Engine
class OuterProductEngine : public OuterSpaceModule {
private:
    OuterProductAlgorithm algorithm;
    CentralControlProcessor central_control;
    
    // Computation state
    uint64_t multiply_phase_cycles;
    uint64_t merge_phase_cycles;
    double multiply_bandwidth_utilization;
    double merge_bandwidth_utilization;
    
public:
    OuterProductEngine() : OuterSpaceModule("OuterProductEngine"),
                          multiply_phase_cycles(0), merge_phase_cycles(0),
                          multiply_bandwidth_utilization(0.0), merge_bandwidth_utilization(0.0) {
        reset();
    }
    
    // Execute complete outer product multiplication
    bool execute_spgemm(const std::vector<SparseElement>& matrix_elements,
                       uint32_t rows, uint32_t cols) {
        
        // Initialize algorithm
        if (!algorithm.load_matrices(matrix_elements, rows, cols)) {
            return false;
        }
        
        // Initialize central control
        CompressedRowMatrix temp_cr = CompressedRowMatrix::from_sparse_elements(matrix_elements, rows, cols);
        CompressedColumnMatrix temp_cc = CompressedColumnMatrix::from_cr_matrix(temp_cr);
        
        if (!central_control.initialize_computation(temp_cc, temp_cr)) {
            return false;
        }
        
        return true;
    }
    
    // Process outer product computation
    void process_computation() {
        auto phase = algorithm.get_phase();
        
        switch (phase) {
            case OuterProductAlgorithm::AlgorithmPhase::MULTIPLY:
                process_multiply_phase();
                break;
                
            case OuterProductAlgorithm::AlgorithmPhase::MERGE:
                process_merge_phase();
                break;
                
            default:
                break;
        }
    }
    
    bool is_complete() const {
        return algorithm.get_phase() == OuterProductAlgorithm::AlgorithmPhase::COMPLETE;
    }
    
    CompressedRowMatrix get_result() const {
        return algorithm.get_result_matrix();
    }
    
    // Get performance metrics
    OuterSpacePerformanceCounters get_performance_metrics() const {
        OuterSpacePerformanceCounters counters;
        
        counters.total_cycles = cycle_count;
        counters.multiply_operations = algorithm.get_multiply_operations();
        counters.merge_operations = algorithm.get_merge_operations();
        counters.multiply_phase_cycles = multiply_phase_cycles;
        counters.merge_phase_cycles = merge_phase_cycles;
        counters.multiply_bandwidth_utilization = multiply_bandwidth_utilization;
        counters.merge_bandwidth_utilization = merge_bandwidth_utilization;
        counters.dynamic_allocations = central_control.get_dynamic_allocation_count();
        
        return counters;
    }
    
    void clock_update() override {
        cycle_count++;
        
        // Update algorithm and control
        algorithm.clock_update();
        central_control.clock_update();
        
        // Process computation
        process_computation();
        
        // Track phase-specific cycles
        auto current_phase = algorithm.get_phase();
        if (current_phase == OuterProductAlgorithm::AlgorithmPhase::MULTIPLY) {
            multiply_phase_cycles++;
        } else if (current_phase == OuterProductAlgorithm::AlgorithmPhase::MERGE) {
            merge_phase_cycles++;
        }
    }
    
    void clock_apply() override {
        algorithm.clock_apply();
        central_control.clock_apply();
    }
    
    void reset() override {
        algorithm.reset();
        central_control.reset();
        
        multiply_phase_cycles = 0;
        merge_phase_cycles = 0;
        multiply_bandwidth_utilization = 0.0;
        merge_bandwidth_utilization = 0.0;
        cycle_count = 0;
    }
    
    void print_stats() const override {
        OuterSpaceModule::print_stats();
        
        std::cout << "\n--- Algorithm Stats ---" << std::endl;
        algorithm.print_stats();
        
        std::cout << "\n--- Central Control Stats ---" << std::endl;
        central_control.print_stats();
        
        std::cout << "\n--- Performance Analysis ---" << std::endl;
        std::cout << "  Multiply Phase Cycles: " << multiply_phase_cycles << std::endl;
        std::cout << "  Merge Phase Cycles: " << merge_phase_cycles << std::endl;
        
        if (multiply_phase_cycles > 0 && merge_phase_cycles > 0) {
            double multiply_ratio = (double)multiply_phase_cycles / cycle_count * 100.0;
            double merge_ratio = (double)merge_phase_cycles / cycle_count * 100.0;
            
            std::cout << "  Multiply Phase Ratio: " << multiply_ratio << "%" << std::endl;
            std::cout << "  Merge Phase Ratio: " << merge_ratio << "%" << std::endl;
        }
    }
    
private:
    void process_multiply_phase() {
        // Simulate multiply phase processing
        // In full implementation, this would coordinate with processing tiles
        
        // Generate some partial products for simulation
        static bool multiply_started = false;
        if (!multiply_started) {
            // Simulate outer product computations
            uint32_t num_outer_products = std::min(algorithm.matrix_a_cc.num_cols, algorithm.matrix_b_cr.num_rows);
            
            for (uint32_t i = 0; i < num_outer_products && i < 10; i++) { // Limit for simulation
                auto partial = algorithm.compute_outer_product(i, i);
                algorithm.add_partial_product(partial);
            }
            
            multiply_started = true;
        }
        
        // Check if multiply phase should transition to merge
        if (multiply_phase_cycles > 50) { // Simulate multiply completion
            algorithm.start_merge_phase();
        }
    }
    
    void process_merge_phase() {
        // Simulate merge phase processing
        static bool merge_started = false;
        if (!merge_started) {
            algorithm.merge_partial_products();
            merge_started = true;
        }
    }
};

#endif // OUTER_PRODUCT_ALGORITHM_HPP
