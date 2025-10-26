#ifndef HUFFMAN_SCHEDULER_HPP
#define HUFFMAN_SCHEDULER_HPP

#include "sparch_simulator.hpp"
#include <queue>
#include <functional>

// Huffman Tree Node for scheduling
struct HuffmanNode {
    uint64_t weight;        // Number of non-zeros (cost metric)
    int partial_matrix_id;  // -1 for internal nodes, >= 0 for leaf nodes
    bool is_leaf;
    
    std::shared_ptr<HuffmanNode> left_child;
    std::shared_ptr<HuffmanNode> right_child;
    std::weak_ptr<HuffmanNode> parent;
    
    // For k-way Huffman tree (k > 2)
    std::vector<std::shared_ptr<HuffmanNode>> children;
    
    HuffmanNode(uint64_t w, int id = -1) 
        : weight(w), partial_matrix_id(id), is_leaf(id >= 0) {}
    
    // Comparator for priority queue (min-heap based on weight)
    struct Compare {
        bool operator()(const std::shared_ptr<HuffmanNode>& a, 
                       const std::shared_ptr<HuffmanNode>& b) const {
            return a->weight > b->weight; // Min-heap
        }
    };
};

// Merge Schedule Entry
struct MergeOperation {
    std::vector<int> partial_matrix_ids;  // IDs of partial matrices to merge
    int output_id;                        // ID of the merged result
    int round;                           // Merge round number
    uint64_t estimated_cost;             // Estimated DRAM access cost
    
    MergeOperation() : output_id(-1), round(0), estimated_cost(0) {}
    
    MergeOperation(const std::vector<int>& ids, int out_id, int r, uint64_t cost)
        : partial_matrix_ids(ids), output_id(out_id), round(r), estimated_cost(cost) {}
};

// Huffman Tree Scheduler implementation
class HuffmanScheduler : public SpArchModule {
private:
    // Partial matrix metadata
    struct PartialMatrixInfo {
        uint64_t nnz_count;        // Number of non-zeros
        bool is_available;         // Whether matrix is ready for merging
        bool is_merged;           // Whether matrix has been merged
        int generation;           // Which generation (0 = initial, 1+ = intermediate)
        
        PartialMatrixInfo() : nnz_count(0), is_available(false), is_merged(false), generation(0) {}
        PartialMatrixInfo(uint64_t nnz) : nnz_count(nnz), is_available(true), is_merged(false), generation(0) {}
    };
    
    std::vector<PartialMatrixInfo> partial_matrices;
    
    // Huffman tree
    std::shared_ptr<HuffmanNode> huffman_root;
    
    // Merge schedule
    std::vector<MergeOperation> merge_schedule;
    int current_operation_index;
    
    // Scheduler parameters
    int merger_parallelism;  // k-way merger (e.g., 64-way)
    int num_initial_matrices;
    int next_matrix_id;
    
    // Priority queue for on-the-fly Huffman tree construction
    std::priority_queue<std::shared_ptr<HuffmanNode>, 
                       std::vector<std::shared_ptr<HuffmanNode>>,
                       HuffmanNode::Compare> huffman_queue;
    
    // Current merge round
    int current_round;
    bool schedule_complete;
    
    // Performance metrics
    uint64_t total_estimated_dram_access;
    uint64_t actual_dram_access;
    
public:
    HuffmanScheduler(int k_way = SpArchConfig::MAX_MERGE_ARRAYS) 
        : SpArchModule("HuffmanScheduler"), current_operation_index(0),
          merger_parallelism(k_way), num_initial_matrices(0), next_matrix_id(0),
          current_round(0), schedule_complete(false), 
          total_estimated_dram_access(0), actual_dram_access(0) {
        reset();
    }
    
    // Initialize with partial matrix weights (nnz counts)
    bool initialize(const std::vector<uint64_t>& matrix_weights) {
        reset();
        
        num_initial_matrices = matrix_weights.size();
        partial_matrices.resize(num_initial_matrices);
        
        for (int i = 0; i < num_initial_matrices; i++) {
            partial_matrices[i] = PartialMatrixInfo(matrix_weights[i]);
        }
        
        next_matrix_id = num_initial_matrices;
        
        // Build Huffman tree and generate schedule
        build_huffman_tree();
        generate_merge_schedule();
        
        return true;
    }
    
    // Get next merge operation to perform
    bool get_next_merge_operation(MergeOperation& operation) {
        if (current_operation_index >= (int)merge_schedule.size()) {
            schedule_complete = true;
            return false;
        }
        
        operation = merge_schedule[current_operation_index];
        current_operation_index++;
        
        return true;
    }
    
    // Report completion of a merge operation
    void report_merge_completion(int operation_id, uint64_t actual_cost) {
        if (operation_id < (int)merge_schedule.size()) {
            actual_dram_access += actual_cost;
        }
    }
    
    // Add new partial matrix (for intermediate results)
    int add_partial_matrix(uint64_t nnz_count) {
        int new_id = next_matrix_id++;
        
        if (new_id >= (int)partial_matrices.size()) {
            partial_matrices.resize(new_id + 1);
        }
        
        partial_matrices[new_id] = PartialMatrixInfo(nnz_count);
        partial_matrices[new_id].generation = current_round;
        
        return new_id;
    }
    
    bool is_schedule_complete() const { return schedule_complete; }
    
    uint64_t get_estimated_total_cost() const { return total_estimated_dram_access; }
    uint64_t get_actual_total_cost() const { return actual_dram_access; }
    
    void clock_update() override {
        cycle_count++;
        
        // Scheduler operates on-demand, no per-cycle updates needed
        // In a real implementation, this might handle dynamic rescheduling
    }
    
    void clock_apply() override {
        // No pipeline registers in scheduler
    }
    
    void reset() override {
        partial_matrices.clear();
        huffman_root.reset();
        merge_schedule.clear();
        
        current_operation_index = 0;
        num_initial_matrices = 0;
        next_matrix_id = 0;
        current_round = 0;
        schedule_complete = false;
        
        total_estimated_dram_access = 0;
        actual_dram_access = 0;
        
        // Clear priority queue
        while (!huffman_queue.empty()) {
            huffman_queue.pop();
        }
        
        cycle_count = 0;
    }
    
    void print_stats() const override {
        SpArchModule::print_stats();
        std::cout << "  Initial matrices: " << num_initial_matrices << std::endl;
        std::cout << "  Merge operations: " << merge_schedule.size() << std::endl;
        std::cout << "  Estimated DRAM access: " << total_estimated_dram_access << std::endl;
        std::cout << "  Actual DRAM access: " << actual_dram_access << std::endl;
        std::cout << "  Merger parallelism: " << merger_parallelism << "-way" << std::endl;
        
        if (total_estimated_dram_access > 0 && actual_dram_access > 0) {
            double accuracy = (double)actual_dram_access / total_estimated_dram_access;
            std::cout << "  Cost prediction accuracy: " << accuracy << std::endl;
        }
    }
    
    // Print the merge schedule for debugging
    void print_schedule() const {
        std::cout << "=== Huffman Merge Schedule ===" << std::endl;
        for (size_t i = 0; i < merge_schedule.size(); i++) {
            const auto& op = merge_schedule[i];
            std::cout << "Round " << op.round << ", Operation " << i << ": ";
            std::cout << "Merge [";
            for (size_t j = 0; j < op.partial_matrix_ids.size(); j++) {
                if (j > 0) std::cout << ", ";
                std::cout << op.partial_matrix_ids[j];
            }
            std::cout << "] -> " << op.output_id;
            std::cout << " (cost: " << op.estimated_cost << ")" << std::endl;
        }
    }
    
private:
    void build_huffman_tree() {
        // Clear and initialize priority queue with leaf nodes
        while (!huffman_queue.empty()) {
            huffman_queue.pop();
        }
        
        for (int i = 0; i < num_initial_matrices; i++) {
            auto leaf = std::make_shared<HuffmanNode>(partial_matrices[i].nnz_count, i);
            huffman_queue.push(leaf);
        }
        
        // Build k-way Huffman tree
        build_k_way_huffman_tree();
    }
    
    void build_k_way_huffman_tree() {
        if (huffman_queue.empty()) return;
        
        // Calculate initial merge size according to Formula 1 from paper
        int k = merger_parallelism;
        int n = huffman_queue.size();
        int k_init = ((n - 2) % (k - 1)) + 2;
        
        // First merge: merge k_init nodes
        if (huffman_queue.size() >= (size_t)k_init) {
            std::vector<std::shared_ptr<HuffmanNode>> initial_children;
            uint64_t total_weight = 0;
            
            for (int i = 0; i < k_init && !huffman_queue.empty(); i++) {
                auto node = huffman_queue.top();
                huffman_queue.pop();
                initial_children.push_back(node);
                total_weight += node->weight;
            }
            
            auto internal_node = std::make_shared<HuffmanNode>(total_weight);
            internal_node->children = initial_children;
            
            // Set parent pointers
            for (auto child : initial_children) {
                child->parent = internal_node;
            }
            
            huffman_queue.push(internal_node);
        }
        
        // Subsequent merges: always merge k nodes
        while (huffman_queue.size() >= (size_t)k) {
            std::vector<std::shared_ptr<HuffmanNode>> children;
            uint64_t total_weight = 0;
            
            for (int i = 0; i < k && !huffman_queue.empty(); i++) {
                auto node = huffman_queue.top();
                huffman_queue.pop();
                children.push_back(node);
                total_weight += node->weight;
            }
            
            auto internal_node = std::make_shared<HuffmanNode>(total_weight);
            internal_node->children = children;
            
            // Set parent pointers
            for (auto child : children) {
                child->parent = internal_node;
            }
            
            huffman_queue.push(internal_node);
        }
        
        // The remaining node is the root
        if (!huffman_queue.empty()) {
            huffman_root = huffman_queue.top();
        }
    }
    
    void generate_merge_schedule() {
        merge_schedule.clear();
        total_estimated_dram_access = 0;
        
        if (!huffman_root) return;
        
        // Generate schedule by traversing Huffman tree bottom-up
        std::vector<std::shared_ptr<HuffmanNode>> processing_queue;
        processing_queue.push_back(huffman_root);
        
        int round = 0;
        
        while (!processing_queue.empty()) {
            std::vector<std::shared_ptr<HuffmanNode>> next_level;
            
            for (auto node : processing_queue) {
                if (!node->is_leaf && !node->children.empty()) {
                    // Create merge operation for this node
                    std::vector<int> input_ids;
                    
                    for (auto child : node->children) {
                        if (child->is_leaf) {
                            input_ids.push_back(child->partial_matrix_id);
                        } else {
                            // This child represents an intermediate result
                            // In a complete implementation, we'd track these IDs
                            input_ids.push_back(next_matrix_id++);
                        }
                        
                        next_level.push_back(child);
                    }
                    
                    int output_id = node->is_leaf ? node->partial_matrix_id : next_matrix_id++;
                    uint64_t estimated_cost = node->weight; // Simplified cost model
                    
                    MergeOperation op(input_ids, output_id, round, estimated_cost);
                    merge_schedule.push_back(op);
                    
                    total_estimated_dram_access += estimated_cost;
                }
            }
            
            processing_queue = next_level;
            round++;
        }
        
        // Sort schedule by round (may not be necessary if generated in order)
        std::sort(merge_schedule.begin(), merge_schedule.end(),
                 [](const MergeOperation& a, const MergeOperation& b) {
                     return a.round < b.round;
                 });
    }
};

#endif // HUFFMAN_SCHEDULER_HPP
