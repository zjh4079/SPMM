#ifndef PROCESSING_ELEMENT_HPP
#define PROCESSING_ELEMENT_HPP

#include "outerspace_simulator.hpp"

// Outstanding Request Queue for memory operations
class OutstandingRequestQueue : public OuterSpaceModule {
private:
    std::vector<OutstandingRequest> requests;
    size_t max_entries;
    uint64_t next_request_id;
    
public:
    OutstandingRequestQueue(size_t max_size = OuterSpaceConfig::OUTSTANDING_REQUESTS) 
        : OuterSpaceModule("OutstandingRequestQueue"), max_entries(max_size), next_request_id(0) {
        requests.reserve(max_size);
        reset();
    }
    
    // Issue new memory request
    bool issue_request(uint64_t address, bool is_read, int pe_id) {
        if (requests.size() >= max_entries) return false;
        
        int latency = OuterSpaceConfig::HBM_ACCESS_LATENCY_NS_MIN + 
                     (rand() % (OuterSpaceConfig::HBM_ACCESS_LATENCY_NS_MAX - 
                               OuterSpaceConfig::HBM_ACCESS_LATENCY_NS_MIN));
        
        requests.emplace_back(address, is_read, latency, pe_id, next_request_id++);
        return true;
    }
    
    // Check for completed requests
    std::vector<OutstandingRequest> get_completed_requests() {
        std::vector<OutstandingRequest> completed;
        
        for (auto it = requests.begin(); it != requests.end(); ) {
            if (it->latency_remaining <= 0) {
                // Simulate data for read requests
                if (it->is_read) {
                    it->data.resize(8, 1.0); // 64B / 8B per double = 8 elements
                }
                completed.push_back(*it);
                it = requests.erase(it);
            } else {
                ++it;
            }
        }
        
        return completed;
    }
    
    bool is_full() const { return requests.size() >= max_entries; }
    size_t size() const { return requests.size(); }
    
    void clock_update() override {
        cycle_count++;
        
        // Update latencies of outstanding requests
        for (auto& req : requests) {
            req.latency_remaining--;
        }
    }
    
    void clock_apply() override {
        // No pipeline registers needed
    }
    
    void reset() override {
        requests.clear();
        next_request_id = 0;
        cycle_count = 0;
    }
};

// ALU with floating point unit for PE
class ALUFPU : public OuterSpaceModule {
private:
    // ALU operations
    double operand_a, operand_b;
    double result;
    bool operation_pending;
    
    // Pipeline stages for floating point operations
    struct FPOperation {
        enum class Type { MULTIPLY, ADD, NONE } type;
        double op_a, op_b;
        double result;
        int cycles_remaining;
        
        FPOperation() : type(Type::NONE), op_a(0.0), op_b(0.0), result(0.0), cycles_remaining(0) {}
    };
    
    std::queue<FPOperation> fp_pipeline;
    static constexpr int FP_MULTIPLY_LATENCY = 4; // cycles
    static constexpr int FP_ADD_LATENCY = 2;      // cycles
    
public:
    ALUFPU() : OuterSpaceModule("ALUFPU"), operand_a(0.0), operand_b(0.0), 
               result(0.0), operation_pending(false) {
        reset();
    }
    
    // Issue multiply operation
    bool multiply(double a, double b) {
        if (operation_pending) return false;
        
        FPOperation op;
        op.type = FPOperation::Type::MULTIPLY;
        op.op_a = a;
        op.op_b = b;
        op.cycles_remaining = FP_MULTIPLY_LATENCY;
        
        fp_pipeline.push(op);
        operation_pending = true;
        return true;
    }
    
    // Issue add operation
    bool add(double a, double b) {
        if (operation_pending) return false;
        
        FPOperation op;
        op.type = FPOperation::Type::ADD;
        op.op_a = a;
        op.op_b = b;
        op.cycles_remaining = FP_ADD_LATENCY;
        
        fp_pipeline.push(op);
        operation_pending = true;
        return true;
    }
    
    // Get result if available
    bool get_result(double& res) {
        if (!fp_pipeline.empty() && fp_pipeline.front().cycles_remaining <= 0) {
            res = fp_pipeline.front().result;
            fp_pipeline.pop();
            operation_pending = !fp_pipeline.empty();
            return true;
        }
        return false;
    }
    
    bool has_result() const {
        return !fp_pipeline.empty() && fp_pipeline.front().cycles_remaining <= 0;
    }
    
    bool is_busy() const { return operation_pending; }
    
    void clock_update() override {
        cycle_count++;
        
        // Process floating point pipeline
        if (!fp_pipeline.empty()) {
            auto& current_op = fp_pipeline.front();
            if (current_op.cycles_remaining > 0) {
                current_op.cycles_remaining--;
            }
            
            // Complete operation when ready
            if (current_op.cycles_remaining == 0) {
                switch (current_op.type) {
                    case FPOperation::Type::MULTIPLY:
                        current_op.result = current_op.op_a * current_op.op_b;
                        break;
                    case FPOperation::Type::ADD:
                        current_op.result = current_op.op_a + current_op.op_b;
                        break;
                    default:
                        current_op.result = 0.0;
                }
            }
        }
    }
    
    void clock_apply() override {
        // Apply pipeline registers
    }
    
    void reset() override {
        while (!fp_pipeline.empty()) {
            fp_pipeline.pop();
        }
        operand_a = operand_b = result = 0.0;
        operation_pending = false;
        cycle_count = 0;
    }
};

// Scratchpad memory for PE local storage
class ScratchpadMemory : public OuterSpaceModule {
private:
    std::vector<uint8_t> memory;
    size_t size_bytes;
    
    // Simple address mapping
    std::unordered_map<uint64_t, std::vector<double>> stored_data;
    
public:
    ScratchpadMemory(size_t size = OuterSpaceConfig::PE_SCRATCHPAD_SIZE) 
        : OuterSpaceModule("ScratchpadMemory"), size_bytes(size) {
        memory.resize(size_bytes);
        reset();
    }
    
    // Store data at address
    bool store(uint64_t address, const std::vector<double>& data) {
        // Simplified - just use map for simulation
        stored_data[address] = data;
        return true;
    }
    
    // Load data from address
    bool load(uint64_t address, std::vector<double>& data) {
        auto it = stored_data.find(address);
        if (it != stored_data.end()) {
            data = it->second;
            return true;
        }
        return false;
    }
    
    size_t capacity() const { return size_bytes; }
    size_t used_space() const { return stored_data.size() * 64; } // Rough estimate
    
    void clock_update() override {
        cycle_count++;
        // Scratchpad is single-cycle access
    }
    
    void clock_apply() override {
        // No pipeline registers
    }
    
    void reset() override {
        stored_data.clear();
        std::fill(memory.begin(), memory.end(), 0);
        cycle_count = 0;
    }
    
    void print_stats() const override {
        OuterSpaceModule::print_stats();
        std::cout << "  Capacity: " << size_bytes << " bytes" << std::endl;
        std::cout << "  Used: " << used_space() << " bytes" << std::endl;
        std::cout << "  Utilization: " << (double)used_space() / size_bytes * 100.0 << "%" << std::endl;
    }
};

// Processing Element - core computational unit of OuterSPACE
class ProcessingElement : public OuterSpaceModule {
private:
    int pe_id;
    int tile_id;
    
    // Core components
    std::unique_ptr<ALUFPU> alu_fpu;
    std::unique_ptr<ScratchpadMemory> scratchpad;
    std::unique_ptr<OutstandingRequestQueue> request_queue;
    
    // Work queue for instructions
    PipelineFIFO<WorkQueueEntry> work_queue;
    
    // PE state
    enum class PEState {
        IDLE,
        MULTIPLY_PHASE,
        MERGE_PHASE,
        STALLED,
        COMPLETED
    } current_state;
    
    // Data for current operation
    std::vector<std::pair<uint32_t, double>> current_column_a;
    std::vector<std::pair<uint32_t, double>> current_row_b;
    PartialProductMatrix current_partial;
    
    // Outer product computation state
    size_t multiply_index_a, multiply_index_b;
    bool outer_product_active;
    
    // Performance tracking
    uint64_t operations_completed;
    uint64_t cycles_stalled;
    uint64_t cycles_active;
    
public:
    ProcessingElement(int id, int tile) : OuterSpaceModule("ProcessingElement_" + std::to_string(id)), 
                                         pe_id(id), tile_id(tile), 
                                         work_queue(32), current_state(PEState::IDLE),
                                         multiply_index_a(0), multiply_index_b(0), outer_product_active(false),
                                         operations_completed(0), cycles_stalled(0), cycles_active(0) {
        
        // Initialize components
        alu_fpu = std::make_unique<ALUFPU>();
        scratchpad = std::make_unique<ScratchpadMemory>();
        request_queue = std::make_unique<OutstandingRequestQueue>();
        
        reset();
    }
    
    int get_pe_id() const { return pe_id; }
    int get_tile_id() const { return tile_id; }
    
    // Add work to PE's queue
    bool add_work(const WorkQueueEntry& work) {
        return work_queue.push(work);
    }
    
    // Start multiply phase with column A and row B
    bool start_multiply_phase(const std::vector<std::pair<uint32_t, double>>& col_a,
                             const std::vector<std::pair<uint32_t, double>>& row_b,
                             uint32_t col_idx, uint32_t row_idx) {
        if (current_state != PEState::IDLE) return false;
        
        current_column_a = col_a;
        current_row_b = row_b;
        current_partial = PartialProductMatrix(col_idx, row_idx);
        
        multiply_index_a = 0;
        multiply_index_b = 0;
        outer_product_active = true;
        current_state = PEState::MULTIPLY_PHASE;
        
        return true;
    }
    
    // Get completed partial product matrix
    bool get_partial_product(PartialProductMatrix& partial) {
        if (current_partial.is_ready) {
            partial = current_partial;
            current_partial = PartialProductMatrix();
            return true;
        }
        return false;
    }
    
    bool has_partial_product() const { return current_partial.is_ready; }
    
    PEState get_state() const { return current_state; }
    
    bool is_idle() const { return current_state == PEState::IDLE; }
    bool is_active() const { 
        return current_state == PEState::MULTIPLY_PHASE || current_state == PEState::MERGE_PHASE; 
    }
    
    // **FIX**: Expose operation statistics
    uint64_t get_completed_operations() const { return operations_completed; }
    uint64_t get_active_cycles() const { return cycles_active; }
    uint64_t get_stall_cycles() const { return cycles_stalled; }
    
    void clock_update() override {
        cycle_count++;
        
        // Update components
        alu_fpu->clock_update();
        scratchpad->clock_update();
        request_queue->clock_update();
        
        // Process PE state machine
        process_pe_state();
        
        // Update performance counters
        if (is_active()) {
            cycles_active++;
        } else {
            cycles_stalled++;
        }
    }
    
    void clock_apply() override {
        alu_fpu->clock_apply();
        scratchpad->clock_apply();
        request_queue->clock_apply();
    }
    
    void reset() override {
        alu_fpu->reset();
        scratchpad->reset();
        request_queue->reset();
        
        work_queue.clear();
        current_state = PEState::IDLE;
        current_column_a.clear();
        current_row_b.clear();
        current_partial = PartialProductMatrix();
        
        multiply_index_a = multiply_index_b = 0;
        outer_product_active = false;
        operations_completed = 0;
        cycles_stalled = cycles_active = 0;
        cycle_count = 0;
    }
    
    void print_stats() const override {
        OuterSpaceModule::print_stats();
        std::cout << "  Operations Completed: " << operations_completed << std::endl;
        std::cout << "  Active Cycles: " << cycles_active << std::endl;
        std::cout << "  Stalled Cycles: " << cycles_stalled << std::endl;
        
        if (cycle_count > 0) {
            double utilization = (double)cycles_active / cycle_count * 100.0;
            std::cout << "  Utilization: " << utilization << "%" << std::endl;
        }
        
        scratchpad->print_stats();
    }
    
private:
    void process_pe_state() {
        switch (current_state) {
            case PEState::MULTIPLY_PHASE:
                process_multiply_phase();
                break;
                
            case PEState::MERGE_PHASE:
                process_merge_phase();
                break;
                
            case PEState::IDLE:
                process_work_queue();
                break;
                
            case PEState::STALLED:
                check_stall_conditions();
                break;
                
            default:
                break;
        }
    }
    
    void process_multiply_phase() {
        if (!outer_product_active) return;
        
        // **FIX**: Slower, more realistic outer product execution
        static int processing_delay = 0; // Add processing delays
        
        // Perform outer product: column_a[i] * row_b[j] for all i,j
        if (multiply_index_a < current_column_a.size()) {
            if (multiply_index_b < current_row_b.size()) {
                // **FIX**: Add realistic processing delay
                if (processing_delay > 0) {
                    processing_delay--;
                    return; // Still processing
                }
                
                // Get elements
                const auto& elem_a = current_column_a[multiply_index_a];
                const auto& elem_b = current_row_b[multiply_index_b];
                
                uint32_t result_row = elem_a.first;  // row from column A
                uint32_t result_col = elem_b.first;  // col from row B
                
                // Issue multiply operation to ALU
                if (alu_fpu->multiply(elem_a.second, elem_b.second)) {
                    multiply_index_b++;
                    processing_delay = 2; // Add 2-cycle delay for next operation
                    
                    // Check if multiply completes this cycle
                    double multiply_result;
                    if (alu_fpu->get_result(multiply_result)) {
                        // Store result in partial product matrix
                        current_partial.add_result(result_row, result_col, multiply_result);
                        operations_completed++;
                    }
                } else {
                    // ALU busy, stall
                    current_state = PEState::STALLED;
                }
            } else {
                // Finished current row B, move to next column A element
                multiply_index_a++;
                multiply_index_b = 0;
                processing_delay = 3; // Delay between rows
            }
        } else {
            // Completed outer product computation
            current_partial.sort_elements();
            outer_product_active = false;
            current_state = PEState::IDLE;
            
            static bool first_completion = true;
            if (first_completion) {
                std::cout << "PE " << pe_id << ": Outer product completed, " 
                          << operations_completed << " operations done" << std::endl;
                first_completion = false;
            }
        }
    }
    
    void process_merge_phase() {
        // Merge phase processing - simplified for this implementation
        // In full implementation, this would handle merge-sort of partial products
        current_state = PEState::IDLE;
    }
    
    void process_work_queue() {
        WorkQueueEntry work;
        if (work_queue.pop(work)) {
            // Process work item based on type
            switch (work.operation) {
                case WorkQueueEntry::OpType::MULTIPLY:
                    // Handled by multiply phase state
                    break;
                    
                case WorkQueueEntry::OpType::LOAD_COLUMN:
                case WorkQueueEntry::OpType::LOAD_ROW:
                    // Issue memory request
                    if (!request_queue->issue_request(work.address, true, pe_id)) {
                        // Request queue full, push work back and stall
                        work_queue.push(work);
                        current_state = PEState::STALLED;
                    }
                    break;
                    
                case WorkQueueEntry::OpType::STORE_PARTIAL:
                    // Store partial product to memory
                    if (!request_queue->issue_request(work.address, false, pe_id)) {
                        work_queue.push(work);
                        current_state = PEState::STALLED;
                    }
                    break;
                    
                default:
                    break;
            }
        }
    }
    
    void check_stall_conditions() {
        // Check if we can resume from stall
        if (!alu_fpu->is_busy() && !request_queue->is_full()) {
            if (outer_product_active) {
                current_state = PEState::MULTIPLY_PHASE;
            } else {
                current_state = PEState::IDLE;
            }
        }
    }
};

#endif // PROCESSING_ELEMENT_HPP
