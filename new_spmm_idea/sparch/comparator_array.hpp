#ifndef COMPARATOR_ARRAY_HPP
#define COMPARATOR_ARRAY_HPP

#include "sparch_simulator.hpp"
#include <map>

// Comparator Array based Merger implementation
class ComparatorArray : public SpArchModule {
private:
    struct ComparatorTile {
        bool is_geq;  // true if left >= top, false if left < top
        bool is_boundary;
        int group_id;
    };
    
    // Input arrays
    std::vector<SparseElement> left_input;
    std::vector<SparseElement> top_input;
    
    // Comparator array grid
    std::vector<std::vector<ComparatorTile>> comparator_grid;
    
    // Output arrays
    std::vector<SparseElement> merged_output;
    
    // Pipeline registers for clock_apply
    std::vector<SparseElement> next_left_input;
    std::vector<SparseElement> next_top_input;
    std::vector<SparseElement> next_merged_output;
    
    int array_size;
    bool processing;
    
public:
    ComparatorArray(int size = SpArchConfig::ARRAY_MERGER_SIZE) 
        : SpArchModule("ComparatorArray"), array_size(size), processing(false) {
        comparator_grid.resize(array_size, std::vector<ComparatorTile>(array_size));
        reset();
    }
    
    // Set input arrays for merging
    bool set_inputs(const std::vector<SparseElement>& left, 
                   const std::vector<SparseElement>& top) {
        if (processing) return false;
        
        next_left_input = left;
        next_top_input = top;
        return true;
    }
    
    // Get merged output
    std::vector<SparseElement> get_output() {
        std::vector<SparseElement> result = merged_output;
        merged_output.clear();
        return result;
    }
    
    bool is_processing() const { return processing; }
    bool has_output() const { return !merged_output.empty(); }
    
    void clock_update() override {
        cycle_count++;
        
        if (!processing && (!next_left_input.empty() || !next_top_input.empty())) {
            // Start new merge operation
            processing = true;
            
            static bool first_comparator_call = true;
            if (first_comparator_call) {
                std::cout << "ComparatorArray parallel processing started" << std::endl;
                first_comparator_call = false;
            }
            
            // Ensure inputs are limited to array size
            size_t left_size = std::min((size_t)array_size, next_left_input.size());
            size_t top_size = std::min((size_t)array_size, next_top_input.size());
            
            // Perform comparison operation
            perform_comparison(next_left_input, next_top_input, left_size, top_size);
            
            // Generate merged output
            generate_merged_output(left_size, top_size);
            
            // Parallel comparison and boundary detection completed
            
            // Update input arrays (remove processed elements)
            if (left_size < next_left_input.size()) {
                next_left_input.erase(next_left_input.begin(), next_left_input.begin() + left_size);
            } else {
                next_left_input.clear();
            }
            
            if (top_size < next_top_input.size()) {
                next_top_input.erase(next_top_input.begin(), next_top_input.begin() + top_size);
            } else {
                next_top_input.clear();
            }
            
            processing = false;
        }
    }
    
    void clock_apply() override {
        // Apply pipeline registers (simulate flip-flops)
        left_input = next_left_input;
        top_input = next_top_input;
        
        // CRITICAL FIX: Apply output pipeline register!
        merged_output = next_merged_output;
        next_merged_output.clear();
    }
    
    void reset() override {
        left_input.clear();
        top_input.clear();
        merged_output.clear();
        next_left_input.clear();
        next_top_input.clear();
        next_merged_output.clear();
        processing = false;
        cycle_count = 0;
        
        // Reset comparator grid
        for (auto& row : comparator_grid) {
            for (auto& tile : row) {
                tile.is_geq = false;
                tile.is_boundary = false;
                tile.group_id = -1;
            }
        }
    }
    
private:
    void perform_comparison(const std::vector<SparseElement>& left, 
                          const std::vector<SparseElement>& top,
                          size_t left_size, size_t top_size) {
        // Fill comparator grid
        for (size_t i = 0; i < array_size; i++) {
            for (size_t j = 0; j < array_size; j++) {
                if (i < left_size && j < top_size) {
                    // Compare elements: left[i] >= top[j]
                    const SparseElement& left_elem = left[i];
                    const SparseElement& top_elem = top[j];
                    
                    if (left_elem.row != top_elem.row) {
                        comparator_grid[i][j].is_geq = (left_elem.row >= top_elem.row);
                    } else {
                        comparator_grid[i][j].is_geq = (left_elem.col >= top_elem.col);
                    }
                } else {
                    // Padding with boundary conditions
                    comparator_grid[i][j].is_geq = (i >= left_size);
                }
            }
        }
        
        // Add dummy row and column for boundary detection
        identify_boundaries();
        assign_diagonal_groups();
    }
    
    void identify_boundaries() {
        // Identify boundary tiles according to the paper's rules
        for (int i = 0; i < array_size; i++) {
            for (int j = 0; j < array_size; j++) {
                bool is_boundary = false;
                
                // Rule 1: left-top corner is always boundary
                if (i == 0 && j == 0) {
                    is_boundary = true;
                }
                // Rule 2: '>=' tiles in first row are boundaries
                else if (i == 0 && comparator_grid[i][j].is_geq) {
                    is_boundary = true;
                }
                // Rule 3: If tile is '>=' and top neighbor is '<'
                else if (i > 0 && comparator_grid[i][j].is_geq && !comparator_grid[i-1][j].is_geq) {
                    is_boundary = true;
                }
                // Rule 4: If tile is '<' and left neighbor is '>='
                else if (j > 0 && !comparator_grid[i][j].is_geq && comparator_grid[i][j-1].is_geq) {
                    is_boundary = true;
                }
                
                comparator_grid[i][j].is_boundary = is_boundary;
            }
        }
    }
    
    void assign_diagonal_groups() {
        // Assign diagonal group indices
        for (int i = 0; i < array_size; i++) {
            for (int j = 0; j < array_size; j++) {
                comparator_grid[i][j].group_id = i + j;
            }
        }
    }
    
    void generate_merged_output(size_t left_size, size_t top_size) {
        next_merged_output.clear();
        
        // Handle edge cases: one side empty
        if (left_size == 0 && top_size > 0) {
            // Only top input: output all top elements
            for (size_t j = 0; j < top_size; j++) {
                next_merged_output.push_back(next_top_input[j]);
            }
            std::sort(next_merged_output.begin(), next_merged_output.end());
            return;
        }
        
        if (top_size == 0 && left_size > 0) {
            // Only left input: output all left elements  
            for (size_t i = 0; i < left_size; i++) {
                next_merged_output.push_back(next_left_input[i]);
            }
            std::sort(next_merged_output.begin(), next_merged_output.end());
            return;
        }
        
        if (left_size == 0 && top_size == 0) {
            return; // No input, no output
        }
        
        // Normal case: both sides have data - use parallel comparator logic
        std::map<int, SparseElement> group_outputs;
        
        for (int i = 0; i < array_size; i++) {
            for (int j = 0; j < array_size; j++) {
                if (comparator_grid[i][j].is_boundary && 
                    i < (int)left_size && j < (int)top_size) {
                    
                    int group_id = comparator_grid[i][j].group_id;
                    
                    // Output the smaller element
                    const SparseElement& left_elem = next_left_input[i];
                    const SparseElement& top_elem = next_top_input[j];
                    
                    if (left_elem < top_elem) {
                        group_outputs[group_id] = left_elem;
                    } else {
                        group_outputs[group_id] = top_elem;
                    }
                }
            }
        }
        
        // Convert to sorted output
        for (const auto& pair : group_outputs) {
            next_merged_output.push_back(pair.second);
        }
        
        // Ensure output is sorted
        std::sort(next_merged_output.begin(), next_merged_output.end());
    }
};

// Hierarchical Comparator Array for higher parallelism
class HierarchicalComparatorArray : public SpArchModule {
private:
    std::unique_ptr<ComparatorArray> top_level_array;
    std::vector<std::unique_ptr<ComparatorArray>> low_level_arrays;
    
    // Input chunks
    std::vector<std::vector<SparseElement>> left_chunks;
    std::vector<std::vector<SparseElement>> top_chunks;
    
    // Chunk pairs to process
    std::vector<std::pair<int, int>> chunk_pairs;
    
    // Final output
    std::vector<SparseElement> final_output;
    
    int top_level_size;
    int low_level_size;
    int num_low_level_arrays;
    
public:
    HierarchicalComparatorArray(int top_size = SpArchConfig::TOP_LEVEL_SIZE,
                               int low_size = SpArchConfig::LOW_LEVEL_SIZE)
        : SpArchModule("HierarchicalComparatorArray"), 
          top_level_size(top_size), low_level_size(low_size) {
        
        top_level_array = std::make_unique<ComparatorArray>(top_level_size);
        
        // Calculate number of low level arrays needed
        num_low_level_arrays = (top_size * 2 - 1); // Maximum boundary pairs
        
        for (int i = 0; i < num_low_level_arrays; i++) {
            low_level_arrays.push_back(std::make_unique<ComparatorArray>(low_level_size));
        }
        
        reset();
    }
    
    bool set_inputs(const std::vector<SparseElement>& left, 
                   const std::vector<SparseElement>& top) {
        // Divide inputs into chunks
        divide_into_chunks(left, top);
        return true;
    }
    
    std::vector<SparseElement> get_output() {
        std::vector<SparseElement> result = final_output;
        final_output.clear();
        return result;
    }
    
    bool has_output() const { return !final_output.empty(); }
    
    void clock_update() override {
        cycle_count++;
        
        // Update all sub-arrays
        top_level_array->clock_update();
        for (auto& array : low_level_arrays) {
            array->clock_update();
        }
        
        // Process hierarchical merging logic here
        // This is a simplified version - full implementation would handle
        // the complete hierarchical merging as described in the paper
    }
    
    void clock_apply() override {
        top_level_array->clock_apply();
        for (auto& array : low_level_arrays) {
            array->clock_apply();
        }
    }
    
    void reset() override {
        top_level_array->reset();
        for (auto& array : low_level_arrays) {
            array->reset();
        }
        
        left_chunks.clear();
        top_chunks.clear();
        chunk_pairs.clear();
        final_output.clear();
        cycle_count = 0;
    }
    
private:
    void divide_into_chunks(const std::vector<SparseElement>& left,
                           const std::vector<SparseElement>& top) {
        left_chunks.clear();
        top_chunks.clear();
        
        // Divide left array into chunks of low_level_size
        for (size_t i = 0; i < left.size(); i += low_level_size) {
            size_t end = std::min(i + low_level_size, left.size());
            left_chunks.emplace_back(left.begin() + i, left.begin() + end);
        }
        
        // Divide top array into chunks of low_level_size  
        for (size_t i = 0; i < top.size(); i += low_level_size) {
            size_t end = std::min(i + low_level_size, top.size());
            top_chunks.emplace_back(top.begin() + i, top.begin() + end);
        }
    }
};

#endif // COMPARATOR_ARRAY_HPP
