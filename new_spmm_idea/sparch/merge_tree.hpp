#ifndef MERGE_TREE_HPP
#define MERGE_TREE_HPP

#include "sparch_simulator.hpp"
#include "comparator_array.hpp"

// Merge Tree Node
class MergeTreeNode {
public:
    PipelineFIFO<SparseElement> fifo;
    std::unique_ptr<ComparatorArray> merger;
    int level;
    int node_id;
    bool is_leaf;
    bool is_root;
    
    // Child and parent pointers
    std::shared_ptr<MergeTreeNode> left_child;
    std::shared_ptr<MergeTreeNode> right_child;
    std::shared_ptr<MergeTreeNode> parent;
    
    MergeTreeNode(int fifo_size = 1024, int level = 0, int id = 0) 
        : fifo(fifo_size), level(level), node_id(id), is_leaf(false), is_root(false) {
        merger = std::make_unique<ComparatorArray>();
    }
    
    bool push_data(const SparseElement& element) {
        return fifo.push(element);
    }
    
    bool pop_data(SparseElement& element) {
        return fifo.pop(element);
    }
    
    bool is_empty() const { return fifo.empty(); }
    bool is_full() const { return fifo.full(); }
    size_t size() const { return fifo.size(); }
    
    void clear() {
        fifo.clear();
        merger->reset();
    }
};

// 6-layer Merge Tree implementation
class MergeTree : public SpArchModule {
private:
    std::vector<std::vector<std::shared_ptr<MergeTreeNode>>> tree_levels;
    std::shared_ptr<MergeTreeNode> root_node;
    
    int num_layers;
    int max_arrays;  // Maximum number of arrays to merge simultaneously
    
    // Input ports for partial matrices
    std::vector<PipelineFIFO<SparseElement>> input_ports;
    
    // Output buffer
    PipelineFIFO<SparseElement> output_buffer;
    
    // Adders for same-location elements
    struct AdderStage {
        std::vector<SparseElement> input_buffer;
        std::vector<SparseElement> output_buffer;
        bool processing;
        
        AdderStage() : processing(false) {}
    };
    AdderStage adder_stage;
    
    // Zero eliminator for compressing zeroes
    struct ZeroEliminatorStage {
        std::vector<SparseElement> input_buffer;
        std::vector<SparseElement> output_buffer;
        std::vector<int> zero_count;
        bool processing;
        
        ZeroEliminatorStage() : processing(false) {}
    };
    ZeroEliminatorStage zero_eliminator_stage;
    
    // Performance tracking
    uint64_t merge_operations_count;
    uint64_t elements_processed;
    
public:
    MergeTree(int layers = SpArchConfig::MERGE_TREE_LAYERS, 
              int max_parallel = SpArchConfig::MAX_MERGE_ARRAYS)
        : SpArchModule("MergeTree"), num_layers(layers), max_arrays(max_parallel),
          output_buffer(1024), merge_operations_count(0), elements_processed(0) {
        
        build_tree();
        
        // Initialize input ports
        input_ports.resize(max_arrays, PipelineFIFO<SparseElement>(1024));
        
        reset();
    }
    
    // Push partial matrix to specific input port
    bool push_partial_matrix(int port_id, const std::vector<SparseElement>& matrix) {
        if (port_id >= max_arrays) return false;
        
        for (const auto& element : matrix) {
            if (!input_ports[port_id].push(element)) {
                return false; // Port full
            }
        }
        return true;
    }
    
    // Get merged output
    bool get_output(std::vector<SparseElement>& output) {
        output.clear();
        SparseElement element;
        while (output_buffer.pop(element)) {
            output.push_back(element);
        }
        return !output.empty();
    }
    
    bool has_output() const { return !output_buffer.empty(); }
    bool can_accept_input(int port_id) const {
        return port_id < max_arrays && !input_ports[port_id].full();
    }
    
    void clock_update() override {
        cycle_count++;
        
        // Update all tree nodes
        update_tree_nodes();
        
        // Process adder stage
        update_adder_stage();
        
        // Process zero eliminator stage
        update_zero_eliminator_stage();
        
        // Feed data from input ports to leaf nodes
        feed_input_to_leaves();
        
        // Collect output from root
        collect_output_from_root();
    }
    
    void clock_apply() override {
        // Apply all pipeline registers in the tree (ACTIVATE ComparatorArray pipeline!)
        for (auto& level : tree_levels) {
            for (auto& node : level) {
                if (node->merger) {
                    node->merger->clock_apply(); // This activates ComparatorArray pipeline registers
                }
            }
        }
    }
    
    void reset() override {
        // Reset all tree nodes
        for (auto& level : tree_levels) {
            for (auto& node : level) {
                node->clear();
            }
        }
        
        // Clear input ports
        for (auto& port : input_ports) {
            port.clear();
        }
        
        // Clear output buffer
        output_buffer.clear();
        
        // Reset processing stages
        adder_stage.input_buffer.clear();
        adder_stage.output_buffer.clear();
        adder_stage.processing = false;
        
        zero_eliminator_stage.input_buffer.clear();
        zero_eliminator_stage.output_buffer.clear();
        zero_eliminator_stage.zero_count.clear();
        zero_eliminator_stage.processing = false;
        
        cycle_count = 0;
        merge_operations_count = 0;
        elements_processed = 0;
    }
    
    void print_stats() const override {
        SpArchModule::print_stats();
        std::cout << "  Merge Operations: " << merge_operations_count << std::endl;
        std::cout << "  Elements Processed: " << elements_processed << std::endl;
        std::cout << "  Average Elements/Cycle: " << 
            (cycle_count > 0 ? (double)elements_processed / cycle_count : 0.0) << std::endl;
    }
    
private:
    void build_tree() {
        tree_levels.clear();
        tree_levels.resize(num_layers);
        
        // Build tree bottom-up
        int nodes_at_level = max_arrays;
        
        // Create leaf level (level 0)
        for (int i = 0; i < nodes_at_level; i++) {
            auto node = std::make_shared<MergeTreeNode>(1024, 0, i);
            node->is_leaf = true;
            tree_levels[0].push_back(node);
        }
        
        // Create internal levels
        for (int level = 1; level < num_layers; level++) {
            nodes_at_level = (nodes_at_level + 1) / 2; // Binary tree
            
            for (int i = 0; i < nodes_at_level; i++) {
                auto node = std::make_shared<MergeTreeNode>(1024, level, i);
                
                // Connect to children from previous level
                int left_child_idx = i * 2;
                int right_child_idx = i * 2 + 1;
                
                if (left_child_idx < (int)tree_levels[level - 1].size()) {
                    node->left_child = tree_levels[level - 1][left_child_idx];
                    tree_levels[level - 1][left_child_idx]->parent = node;
                }
                
                if (right_child_idx < (int)tree_levels[level - 1].size()) {
                    node->right_child = tree_levels[level - 1][right_child_idx];
                    tree_levels[level - 1][right_child_idx]->parent = node;
                }
                
                tree_levels[level].push_back(node);
            }
        }
        
        // Set root node
        if (!tree_levels.empty() && !tree_levels.back().empty()) {
            root_node = tree_levels.back()[0];
            root_node->is_root = true;
        }
    }
    
    void update_tree_nodes() {
        // SIMPLIFIED VERSION: Direct pass-through with basic merging
        // This preserves the tree architecture but simplifies the data flow
        
        // Step 1: Move data from leaf nodes upward (simplified)
        for (auto& leaf_node : tree_levels[0]) {
            if (leaf_node->is_leaf && leaf_node->parent) {
                SparseElement element;
                int transferred = 0;
                while (leaf_node->pop_data(element) && transferred < 32) { // Limit batch size
                    if (leaf_node->parent->push_data(element)) {
                        elements_processed++;
                        transferred++;
                        
                        // Leaf data transferred to parent node
                    } else {
                        // Parent is full, push back and break
                        leaf_node->push_data(element);
                        break;
                    }
                }
            }
        }
        
        // Step 2: Process internal levels using ComparatorArray (REAL SPARCH LOGIC)
        for (int level = 1; level < num_layers; level++) {
            for (auto& node : tree_levels[level]) {
                if (!node->is_leaf && node->merger) {
                    // Collect data from children for ComparatorArray processing
                    std::vector<SparseElement> left_data, right_data;
                    
                    // Get data from left child
                    if (node->left_child) {
                        SparseElement element;
                        while (node->left_child->pop_data(element) && left_data.size() < 16) {
                            left_data.push_back(element);
                        }
                    }
                    
                    // Get data from right child
                    if (node->right_child) {
                        SparseElement element;
                        while (node->right_child->pop_data(element) && right_data.size() < 16) {
                            right_data.push_back(element);
                        }
                    }
                    
                    // ComparatorArray data collection complete
                    
                    // ComparatorArray processes real data flow (SpArch core innovation!)
                    
                    if (!left_data.empty() || !right_data.empty()) {
                        // Set inputs to ComparatorArray
                        if (node->merger->set_inputs(left_data, right_data)) {
                            // Process with parallel comparator logic
                            node->merger->clock_update();
                            
                            // CRITICAL: Apply pipeline registers immediately after update!
                            node->merger->clock_apply();
                            
                            // Get parallel-merged results (now properly available)
                            // Remove buggy static check - verify output every time
                            
                            if (node->merger->has_output()) {
                                auto parallel_merged = node->merger->get_output();
                                
                                static bool first_comparator_activation = true;
                                if (first_comparator_activation) {
                                    std::cout << "ComparatorArray 16x16 parallel merging activated!" << std::endl;
                                    first_comparator_activation = false;
                                }
                                
                                // Apply additional processing (adder + zero elimination)
                                std::vector<SparseElement> final_merged = apply_adder_logic(parallel_merged);
                                
                                // Push results up the tree
                                for (const auto& element : final_merged) {
                                    if (node->parent) {
                                        node->parent->push_data(element);
                                    } else if (node->is_root) {
                                        // Root output goes to adder stage
                                        adder_stage.input_buffer.push_back(element);
                                        
                                        static bool first_root_output = true;
                                        if (first_root_output) {
                                            std::cout << "Final merge stage: Root node processing complete" << std::endl;
                                            first_root_output = false;
                                        }
                                    }
                                    elements_processed++;
                                }
                                
                                merge_operations_count++;
                            }
                        }
                    }
                }
            }
        }
    }
    
    // Apply adder and zero elimination logic after ComparatorArray processing
    std::vector<SparseElement> apply_adder_logic(const std::vector<SparseElement>& comparator_output) {
        if (comparator_output.empty()) return {};
        
        std::vector<SparseElement> sorted_output = comparator_output;
        std::sort(sorted_output.begin(), sorted_output.end());
        
        std::vector<SparseElement> final_output;
        
        for (size_t i = 0; i < sorted_output.size(); i++) {
            SparseElement current = sorted_output[i];
            
            // Add same-location elements (adder stage)
            while (i + 1 < sorted_output.size() && 
                   sorted_output[i + 1] == current) {
                current.value += sorted_output[i + 1].value;
                i++;
            }
            
            // Zero elimination stage
            if (current.value != 0.0) {
                final_output.push_back(current);
            }
        }
        
        return final_output;
    }
    
    void feed_input_to_leaves() {
        // Feed data from input ports to corresponding leaf nodes
        for (int i = 0; i < (int)tree_levels[0].size() && i < (int)input_ports.size(); i++) {
            auto& leaf_node = tree_levels[0][i];
            auto& input_port = input_ports[i];
            
            SparseElement element;
            while (input_port.pop(element) && leaf_node->push_data(element)) {
                // Data transferred successfully
            }
        }
    }
    
    void collect_output_from_root() {
        if (root_node) {
            SparseElement element;
            while (root_node->pop_data(element)) {
                // Process through adder stage
                adder_stage.input_buffer.push_back(element);
            }
        }
    }
    
    void update_adder_stage() {
        if (!adder_stage.processing && !adder_stage.input_buffer.empty()) {
            adder_stage.processing = true;
            adder_stage.output_buffer.clear();
            
            // Sort input buffer
            std::sort(adder_stage.input_buffer.begin(), adder_stage.input_buffer.end());
            
            // Add adjacent same-location elements
            for (size_t i = 0; i < adder_stage.input_buffer.size(); i++) {
                SparseElement current = adder_stage.input_buffer[i];
                
                // Check if next element has same location
                while (i + 1 < adder_stage.input_buffer.size() && 
                       adder_stage.input_buffer[i + 1] == current) {
                    current.value += adder_stage.input_buffer[i + 1].value;
                    i++; // Skip the added element
                }
                
                // Only keep non-zero elements
                if (current.value != 0.0) {
                    adder_stage.output_buffer.push_back(current);
                }
            }
            
            adder_stage.input_buffer.clear();
            adder_stage.processing = false;
            
            // Feed to zero eliminator
            zero_eliminator_stage.input_buffer.insert(
                zero_eliminator_stage.input_buffer.end(),
                adder_stage.output_buffer.begin(),
                adder_stage.output_buffer.end());
        }
    }
    
    void update_zero_eliminator_stage() {
        if (!zero_eliminator_stage.processing && !zero_eliminator_stage.input_buffer.empty()) {
            zero_eliminator_stage.processing = true;
            zero_eliminator_stage.output_buffer.clear();
            
            // Simple zero elimination - just copy non-zero elements
            for (const auto& element : zero_eliminator_stage.input_buffer) {
                if (element.value != 0.0) {
                    zero_eliminator_stage.output_buffer.push_back(element);
                }
            }
            
            // Push to output buffer
            for (const auto& element : zero_eliminator_stage.output_buffer) {
                output_buffer.push(element);
            }
            
            zero_eliminator_stage.input_buffer.clear();
            zero_eliminator_stage.processing = false;
        }
    }
};

#endif // MERGE_TREE_HPP
