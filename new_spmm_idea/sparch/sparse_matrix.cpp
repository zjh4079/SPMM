#include "sparch_simulator.hpp"
#include <algorithm>

// SparseMatrix method implementations

void SparseMatrix::to_csr(std::vector<double>& values, std::vector<uint32_t>& col_indices, 
                          std::vector<uint32_t>& row_ptr) const {
    values.clear();
    col_indices.clear();
    row_ptr.clear();
    
    if (elements.empty()) {
        row_ptr.resize(rows + 1, 0);
        return;
    }
    
    // Sort elements by row then column
    std::vector<SparseElement> sorted_elements = elements;
    std::sort(sorted_elements.begin(), sorted_elements.end());
    
    // Build CSR arrays
    row_ptr.resize(rows + 1, 0);
    values.reserve(sorted_elements.size());
    col_indices.reserve(sorted_elements.size());
    
    uint32_t current_row = 0;
    for (const auto& elem : sorted_elements) {
        // Fill gaps for empty rows
        while (current_row < elem.row) {
            row_ptr[current_row + 1] = values.size();
            current_row++;
        }
        
        values.push_back(elem.value);
        col_indices.push_back(elem.col);
        
        if (elem.row >= current_row) {
            current_row = elem.row;
        }
    }
    
    // Fill remaining row pointers
    while (current_row < rows) {
        row_ptr[current_row + 1] = values.size();
        current_row++;
    }
}

void SparseMatrix::from_csr(const std::vector<double>& values, const std::vector<uint32_t>& col_indices,
                           const std::vector<uint32_t>& row_ptr, uint32_t num_rows, uint32_t num_cols) {
    elements.clear();
    rows = num_rows;
    cols = num_cols;
    
    if (values.empty() || row_ptr.size() < rows + 1) {
        return;
    }
    
    elements.reserve(values.size());
    
    for (uint32_t row = 0; row < rows; row++) {
        uint32_t start = row_ptr[row];
        uint32_t end = row_ptr[row + 1];
        
        for (uint32_t idx = start; idx < end && idx < values.size(); idx++) {
            if (idx < col_indices.size()) {
                elements.emplace_back(row, col_indices[idx], values[idx]);
            }
        }
    }
}
