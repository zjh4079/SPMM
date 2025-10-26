#ifndef MATRIX_CONDENSING_HPP
#define MATRIX_CONDENSING_HPP

#include "sparch_simulator.hpp"

// Matrix Condensing implementation
class MatrixCondenser : public SpArchModule {
private:
    // Original matrix in CSR format
    std::vector<double> csr_values;
    std::vector<uint32_t> csr_col_indices;
    std::vector<uint32_t> csr_row_ptr;
    
    // Condensed matrix representation
    std::vector<std::vector<SparseElement>> condensed_columns;
    
    // Mapping from condensed column to original column indices
    std::vector<std::vector<uint32_t>> condensed_to_original_mapping;
    
    // Matrix dimensions
    uint32_t original_rows, original_cols;
    uint32_t condensed_cols;
    
    // Loading sequence and state
    int current_load_round;
    int elements_per_round;
    bool condensing_complete;
    
    // Pipeline registers
    std::vector<SparseElement> next_condensed_output;
    std::vector<SparseElement> condensed_output;
    
public:
    MatrixCondenser() : SpArchModule("MatrixCondenser"), 
                       original_rows(0), original_cols(0), condensed_cols(0),
                       current_load_round(0), elements_per_round(4), 
                       condensing_complete(false) {
        reset();
    }
    
    // Load matrix in CSR format
    bool load_matrix(const std::vector<double>& values,
                    const std::vector<uint32_t>& col_indices,
                    const std::vector<uint32_t>& row_ptr,
                    uint32_t rows, uint32_t cols) {
        csr_values = values;
        csr_col_indices = col_indices;
        csr_row_ptr = row_ptr;
        original_rows = rows;
        original_cols = cols;
        
        // Perform condensing
        perform_condensing();
        
        // Mark condensing as complete after successful loading
        condensing_complete = true;
        
        return true;
    }
    
    // Load matrix from SparseMatrix object
    bool load_matrix(const SparseMatrix& matrix) {
        std::vector<double> values;
        std::vector<uint32_t> col_indices;
        std::vector<uint32_t> row_ptr;
        
        matrix.to_csr(values, col_indices, row_ptr);
        
        return load_matrix(values, col_indices, row_ptr, matrix.rows, matrix.cols);
    }
    
    // Get number of condensed columns
    uint32_t get_condensed_columns() const { return condensed_cols; }
    
    // Get original matrix dimensions
    std::pair<uint32_t, uint32_t> get_original_dimensions() const {
        return {original_rows, original_cols};
    }
    
    // Load condensed column data (by condensed column index)
    bool load_condensed_column(uint32_t condensed_col_idx, 
                              std::vector<SparseElement>& column_data) {
        if (condensed_col_idx >= condensed_cols) return false;
        
        column_data = condensed_columns[condensed_col_idx];
        return true;
    }
    
    // Get original column indices for a condensed column
    std::vector<uint32_t> get_original_column_indices(uint32_t condensed_col_idx) const {
        if (condensed_col_idx >= condensed_to_original_mapping.size()) {
            return {};
        }
        return condensed_to_original_mapping[condensed_col_idx];
    }
    
    // Get condensed output for current round
    bool get_condensed_output(std::vector<SparseElement>& output) {
        output = condensed_output;
        condensed_output.clear();
        return !output.empty();
    }
    
    bool has_output() const { return !condensed_output.empty(); }
    bool is_complete() const { return condensing_complete; }
    
    // Load next round of condensed columns
    bool load_next_round(int num_columns) {
        if (current_load_round * num_columns >= (int)condensed_cols) {
            condensing_complete = true;
            return false;
        }
        
        next_condensed_output.clear();
        
        for (int i = 0; i < num_columns; i++) {
            uint32_t col_idx = current_load_round * num_columns + i;
            if (col_idx >= condensed_cols) break;
            
            // Load elements from this condensed column
            for (const auto& element : condensed_columns[col_idx]) {
                SparseElement output_element = element;
                // Set the condensed column index
                output_element.col = col_idx;
                next_condensed_output.push_back(output_element);
            }
        }
        
        current_load_round++;
        return true;
    }
    
    void clock_update() override {
        cycle_count++;
        
        // Simple processing - just transfer next output to current output
        if (!next_condensed_output.empty() && condensed_output.empty()) {
            // Process the next condensed output
            // In a real implementation, this would involve more complex data routing
        }
    }
    
    void clock_apply() override {
        // Apply pipeline registers
        condensed_output = next_condensed_output;
        next_condensed_output.clear();
    }
    
    void reset() override {
        csr_values.clear();
        csr_col_indices.clear();
        csr_row_ptr.clear();
        condensed_columns.clear();
        condensed_to_original_mapping.clear();
        
        original_rows = original_cols = condensed_cols = 0;
        current_load_round = 0;
        condensing_complete = false;
        
        next_condensed_output.clear();
        condensed_output.clear();
        cycle_count = 0;
    }
    
    void print_stats() const override {
        SpArchModule::print_stats();
        std::cout << "  Original matrix: " << original_rows << "x" << original_cols << std::endl;
        std::cout << "  Condensed columns: " << condensed_cols << std::endl;
        if (original_cols > 0) {
            double compression_ratio = (double)condensed_cols / original_cols;
            std::cout << "  Compression ratio: " << compression_ratio << std::endl;
            std::cout << "  Reduction factor: " << (original_cols > 0 ? (double)original_cols / condensed_cols : 0) << "x" << std::endl;
        }
    }
    
private:
    void perform_condensing() {
        condensed_columns.clear();
        condensed_to_original_mapping.clear();
        
        if (csr_row_ptr.empty() || original_rows == 0) {
            condensed_cols = 0;
            return;
        }
        
        // Find the maximum number of non-zeros in any row (determines condensed columns)
        uint32_t max_nnz_per_row = 0;
        for (uint32_t row = 0; row < original_rows; row++) {
            uint32_t row_start = csr_row_ptr[row];
            uint32_t row_end = (row + 1 < csr_row_ptr.size()) ? csr_row_ptr[row + 1] : csr_values.size();
            uint32_t nnz_in_row = row_end - row_start;
            max_nnz_per_row = std::max(max_nnz_per_row, nnz_in_row);
        }
        
        condensed_cols = max_nnz_per_row;
        if (condensed_cols == 0) return;
        
        // Initialize condensed columns
        condensed_columns.resize(condensed_cols);
        condensed_to_original_mapping.resize(condensed_cols);
        
        // Condense matrix: push all elements to the left
        for (uint32_t row = 0; row < original_rows; row++) {
            uint32_t row_start = csr_row_ptr[row];
            uint32_t row_end = (row + 1 < csr_row_ptr.size()) ? csr_row_ptr[row + 1] : csr_values.size();
            
            uint32_t condensed_col = 0;
            for (uint32_t idx = row_start; idx < row_end; idx++) {
                if (condensed_col >= condensed_cols) break;
                
                uint32_t original_col = csr_col_indices[idx];
                double value = csr_values[idx];
                
                // Add element to condensed column
                SparseElement element(row, original_col, value);
                condensed_columns[condensed_col].push_back(element);
                
                // Track original column mapping
                auto& mapping = condensed_to_original_mapping[condensed_col];
                if (std::find(mapping.begin(), mapping.end(), original_col) == mapping.end()) {
                    mapping.push_back(original_col);
                }
                
                condensed_col++;
            }
        }
        
        // Sort elements within each condensed column by row index
        for (auto& column : condensed_columns) {
            std::sort(column.begin(), column.end());
        }
    }
};

// Data Loader for dispatching condensed column data to merge tree ports
class DataLoader : public SpArchModule {
private:
    MatrixCondenser* matrix_condenser;
    
    // Output ports to merge tree
    std::vector<PipelineFIFO<SparseElement>> output_ports;
    
    // Current loading state
    int current_round;
    int ports_per_round;
    bool loading_active;
    
    // Dispatch mapping
    std::vector<int> element_to_port_mapping;
    
public:
    DataLoader(int num_ports = 64) : SpArchModule("DataLoader"),
                                    matrix_condenser(nullptr), current_round(0), 
                                    ports_per_round(num_ports), loading_active(false) {
        output_ports.resize(num_ports, PipelineFIFO<SparseElement>(1024));
        reset();
    }
    
    void set_matrix_condenser(MatrixCondenser* condenser) {
        matrix_condenser = condenser;
    }
    
    // Connect to merge tree input port
    bool get_port_data(int port_id, std::vector<SparseElement>& data) {
        if (port_id >= (int)output_ports.size()) return false;
        
        data.clear();
        SparseElement element;
        while (output_ports[port_id].pop(element)) {
            data.push_back(element);
        }
        return !data.empty();
    }
    
    bool start_loading() {
        if (!matrix_condenser) return false;
        
        loading_active = true;
        current_round = 0;
        return true;
    }
    
    bool is_loading_complete() const {
        return matrix_condenser && matrix_condenser->is_complete() && !loading_active;
    }
    
    void clock_update() override {
        cycle_count++;
        
        if (loading_active && matrix_condenser) {
            // Load next round of condensed columns
            if (matrix_condenser->load_next_round(ports_per_round)) {
                std::vector<SparseElement> condensed_data;
                if (matrix_condenser->get_condensed_output(condensed_data)) {
                    dispatch_data_to_ports(condensed_data);
                }
            } else {
                loading_active = false;
            }
        }
    }
    
    void clock_apply() override {
        // Nothing special needed for pipeline registers in this module
    }
    
    void reset() override {
        for (auto& port : output_ports) {
            port.clear();
        }
        
        current_round = 0;
        loading_active = false;
        element_to_port_mapping.clear();
        cycle_count = 0;
    }
    
private:
    void dispatch_data_to_ports(const std::vector<SparseElement>& data) {
        // Dispatch elements to appropriate ports based on condensed column index
        for (const auto& element : data) {
            uint32_t condensed_col = element.col;
            int port_id = condensed_col % output_ports.size();
            
            // Create element with original column information preserved
            SparseElement port_element = element;
            output_ports[port_id].push(port_element);
        }
    }
};

#endif // MATRIX_CONDENSING_HPP
