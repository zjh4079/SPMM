#ifndef ROW_PREFETCHER_HPP
#define ROW_PREFETCHER_HPP

#include "sparch_simulator.hpp"
#include <unordered_map>
#include <list>

// Buffer Line for storing prefetched row data
struct BufferLine {
    uint32_t row_id;
    std::vector<double> data;
    uint32_t next_use_distance;  // Distance to next use (for replacement policy)
    bool valid;
    bool dirty;
    
    BufferLine() : row_id(0), next_use_distance(UINT32_MAX), valid(false), dirty(false) {}
    
    BufferLine(uint32_t rid, const std::vector<double>& row_data, uint32_t distance = UINT32_MAX)
        : row_id(rid), data(row_data), next_use_distance(distance), valid(true), dirty(false) {}
};

// DRAM Channel simulator
class DRAMChannel {
private:
    int channel_id;
    uint64_t bandwidth_bytes_per_cycle;
    
    // Outstanding requests queue
    struct DRAMRequest {
        uint32_t address;
        bool is_read;
        std::vector<double> data;
        int latency_remaining;
        int request_id;
        
        DRAMRequest(uint32_t addr, bool read, int lat, int id) 
            : address(addr), is_read(read), latency_remaining(lat), request_id(id) {}
    };
    
    std::queue<DRAMRequest> pending_requests;
    std::queue<DRAMRequest> completed_requests;
    
    // DRAM latency parameters
    int base_latency_cycles;
    
public:
    DRAMChannel(int id, uint64_t bandwidth = SpArchConfig::HBM_BANDWIDTH_GB_PER_S) 
        : channel_id(id), bandwidth_bytes_per_cycle(bandwidth), base_latency_cycles(100) {}
    
    // Issue read request
    bool issue_read_request(uint32_t address, int request_id) {
        if (pending_requests.size() >= 16) return false; // Channel busy
        
        DRAMRequest req(address, true, base_latency_cycles, request_id);
        pending_requests.push(req);
        return true;
    }
    
    // Check for completed requests
    bool get_completed_request(std::vector<double>& data, int& request_id) {
        if (completed_requests.empty()) return false;
        
        DRAMRequest req = completed_requests.front();
        completed_requests.pop();
        
        data = req.data;
        request_id = req.request_id;
        return true;
    }
    
    // Update DRAM simulation
    void update() {
        // Process pending requests
        if (!pending_requests.empty()) {
            auto& req = pending_requests.front();
            req.latency_remaining--;
            
            if (req.latency_remaining <= 0) {
                // Simulate data read (dummy data for now)
                req.data.resize(SpArchConfig::MATB_ELEMENTS_PER_LINE, 1.0);
                completed_requests.push(req);
                pending_requests.pop();
            }
        }
    }
    
    bool is_busy() const { return !pending_requests.empty(); }
    int get_channel_id() const { return channel_id; }
};

// Row Prefetcher implementation
class RowPrefetcher : public SpArchModule {
private:
    // Prefetch buffer configuration
    static constexpr int BUFFER_LINES = SpArchConfig::MATB_BUFFER_LINES;
    static constexpr int ELEMENTS_PER_LINE = SpArchConfig::MATB_ELEMENTS_PER_LINE;
    static constexpr int BYTES_PER_ELEMENT = SpArchConfig::MATB_BYTES_PER_ELEMENT;
    
    // Prefetch buffer storage
    std::vector<BufferLine> buffer_lines;
    
    // Hash table for associative search (row_id -> buffer line index)
    std::unordered_map<uint32_t, int> row_to_buffer_mapping;
    
    // LRU/Optimal replacement tracking
    std::list<int> lru_order;
    
    // DRAM channels for parallel access
    std::vector<std::unique_ptr<DRAMChannel>> dram_channels;
    
    // Distance list for optimal replacement policy
    std::vector<uint32_t> predicted_access_sequence;
    std::unordered_map<uint32_t, std::list<int>> row_future_accesses;
    
    // Prefetch request queue
    struct PrefetchRequest {
        uint32_t row_id;
        int priority;
        bool urgent;
        
        PrefetchRequest(uint32_t rid, int prio = 0, bool urg = false)
            : row_id(rid), priority(prio), urgent(urg) {}
    };
    
    std::queue<PrefetchRequest> prefetch_queue;
    
    // Performance counters
    uint64_t cache_hits;
    uint64_t cache_misses;
    uint64_t prefetch_requests;
    uint64_t evictions;
    
    // Current access tracking
    int current_access_index;
    
    // Look-ahead FIFO from MatA Column Fetcher
    PipelineFIFO<uint32_t> lookahead_fifo;
    
public:
    RowPrefetcher() : SpArchModule("RowPrefetcher"), 
                     cache_hits(0), cache_misses(0), prefetch_requests(0), evictions(0),
                     current_access_index(0), lookahead_fifo(SpArchConfig::MATA_LOOKAHEAD_BUFFER) {
        
        // Initialize buffer lines
        buffer_lines.resize(BUFFER_LINES);
        
        // Initialize DRAM channels
        for (int i = 0; i < SpArchConfig::MATB_FETCHERS; i++) {
            dram_channels.push_back(std::make_unique<DRAMChannel>(i));
        }
        
        reset();
    }
    
    // Set predicted access sequence for optimal replacement
    void set_access_sequence(const std::vector<uint32_t>& sequence) {
        predicted_access_sequence = sequence;
        current_access_index = 0;
        
        // Build future access mapping
        row_future_accesses.clear();
        for (int i = 0; i < (int)sequence.size(); i++) {
            uint32_t row_id = sequence[i];
            row_future_accesses[row_id].push_back(i);
        }
        
        // Update next use distances for all buffer lines
        update_next_use_distances();
    }
    
    // Process column index from MatA to determine required row
    void process_column_index(uint32_t col_index) {
        // The column index from condensed MatA tells us which row of MatB we need
        lookahead_fifo.push(col_index);
    }
    
    // Request data for a specific row
    bool request_row_data(uint32_t row_id, std::vector<double>& data) {
        // Check if row is in buffer
        auto it = row_to_buffer_mapping.find(row_id);
        if (it != row_to_buffer_mapping.end()) {
            // Cache hit
            int buffer_idx = it->second;
            if (buffer_lines[buffer_idx].valid) {
                data = buffer_lines[buffer_idx].data;
                
                // Update LRU order
                update_lru_order(buffer_idx);
                
                cache_hits++;
                return true;
            }
        }
        
        // Cache miss - but for simulation purposes, generate synthetic data immediately
        // In real implementation, this would trigger DRAM access
        data.clear();
        data.resize(ELEMENTS_PER_LINE, 1.0); // Fill with 1.0 for meaningful multiplication
        
        // Store in buffer for future reuse
        int buffer_idx = find_replacement_victim();
        if (buffer_idx >= 0) {
            // Evict old entry if valid
            if (buffer_lines[buffer_idx].valid) {
                row_to_buffer_mapping.erase(buffer_lines[buffer_idx].row_id);
                evictions++;
            }
            
            // Store new data
            buffer_lines[buffer_idx] = BufferLine(row_id, data, get_next_use_distance(row_id));
            row_to_buffer_mapping[row_id] = buffer_idx;
            update_lru_order(buffer_idx);
        }
        
        cache_misses++;
        return true; // Return data immediately for simulation
    }
    
    // Check if row is available in buffer
    bool is_row_available(uint32_t row_id) {
        auto it = row_to_buffer_mapping.find(row_id);
        return (it != row_to_buffer_mapping.end() && buffer_lines[it->second].valid);
    }
    
    void clock_update() override {
        cycle_count++;
        
        // Update DRAM channels
        for (auto& channel : dram_channels) {
            channel->update();
        }
        
        // Process completed DRAM requests
        process_completed_requests();
        
        // Process prefetch queue
        process_prefetch_queue();
        
        // Process look-ahead FIFO for predictive prefetching
        process_lookahead_prefetch();
        
        // Update access sequence tracking
        update_access_tracking();
    }
    
    void clock_apply() override {
        // Apply any pipeline registers
        // In this implementation, we don't have explicit pipeline registers
    }
    
    void reset() override {
        // Clear buffer lines
        for (auto& line : buffer_lines) {
            line = BufferLine();
        }
        
        // Clear mappings
        row_to_buffer_mapping.clear();
        lru_order.clear();
        
        // Clear access sequence
        predicted_access_sequence.clear();
        row_future_accesses.clear();
        current_access_index = 0;
        
        // Clear queues
        while (!prefetch_queue.empty()) {
            prefetch_queue.pop();
        }
        lookahead_fifo.clear();
        
        // Reset counters
        cache_hits = 0;
        cache_misses = 0;
        prefetch_requests = 0;
        evictions = 0;
        cycle_count = 0;
    }
    
    void print_stats() const override {
        SpArchModule::print_stats();
        std::cout << "  Cache Hits: " << cache_hits << std::endl;
        std::cout << "  Cache Misses: " << cache_misses << std::endl;
        std::cout << "  Prefetch Requests: " << prefetch_requests << std::endl;
        std::cout << "  Evictions: " << evictions << std::endl;
        
        if (cache_hits + cache_misses > 0) {
            double hit_rate = (double)cache_hits / (cache_hits + cache_misses) * 100.0;
            std::cout << "  Hit Rate: " << hit_rate << "%" << std::endl;
        }
        
        std::cout << "  Buffer Utilization: " << get_buffer_utilization() << "%" << std::endl;
    }
    
    double get_hit_rate() const {
        if (cache_hits + cache_misses == 0) return 0.0;
        return (double)cache_hits / (cache_hits + cache_misses);
    }
    
private:
    void issue_prefetch_request(uint32_t row_id, int priority = 0, bool urgent = false) {
        // Check if already in buffer or already requested
        if (is_row_available(row_id)) return;
        
        prefetch_queue.push(PrefetchRequest(row_id, priority, urgent));
        prefetch_requests++;
    }
    
    void process_prefetch_queue() {
        while (!prefetch_queue.empty()) {
            auto request = prefetch_queue.front();
            
            // Find available DRAM channel
            int channel_id = find_available_channel();
            if (channel_id < 0) break; // No available channels
            
            // Issue DRAM request
            uint32_t address = row_to_address(request.row_id);
            if (dram_channels[channel_id]->issue_read_request(address, request.row_id)) {
                prefetch_queue.pop();
            } else {
                break; // Channel became busy
            }
        }
    }
    
    void process_completed_requests() {
        for (auto& channel : dram_channels) {
            std::vector<double> data;
            int row_id;
            
            if (channel->get_completed_request(data, row_id)) {
                // Find buffer line to store the data
                int buffer_idx = find_replacement_victim();
                
                if (buffer_idx >= 0) {
                    // Evict old entry if valid
                    if (buffer_lines[buffer_idx].valid) {
                        row_to_buffer_mapping.erase(buffer_lines[buffer_idx].row_id);
                        evictions++;
                    }
                    
                    // Store new data
                    buffer_lines[buffer_idx] = BufferLine(row_id, data, get_next_use_distance(row_id));
                    row_to_buffer_mapping[row_id] = buffer_idx;
                    
                    // Update LRU order
                    update_lru_order(buffer_idx);
                }
            }
        }
    }
    
    void process_lookahead_prefetch() {
        // Process look-ahead FIFO to predict future accesses
        uint32_t col_index;
        while (lookahead_fifo.pop(col_index)) {
            // Column index maps to required row in MatB
            uint32_t required_row = col_index; // Simplified mapping
            
            // Issue low-priority prefetch request
            issue_prefetch_request(required_row, 1, false);
        }
    }
    
    int find_available_channel() {
        for (int i = 0; i < (int)dram_channels.size(); i++) {
            if (!dram_channels[i]->is_busy()) {
                return i;
            }
        }
        return -1; // No available channels
    }
    
    int find_replacement_victim() {
        // Use optimal replacement policy when available, otherwise LRU
        if (!predicted_access_sequence.empty()) {
            return find_optimal_victim();
        } else {
            return find_lru_victim();
        }
    }
    
    int find_optimal_victim() {
        // Belady's optimal algorithm: evict the line that will be used farthest in future
        int victim_idx = -1;
        uint32_t max_distance = 0;
        
        for (int i = 0; i < BUFFER_LINES; i++) {
            if (!buffer_lines[i].valid) {
                return i; // Use empty line
            }
            
            uint32_t distance = get_next_use_distance(buffer_lines[i].row_id);
            if (distance > max_distance) {
                max_distance = distance;
                victim_idx = i;
            }
        }
        
        return victim_idx;
    }
    
    int find_lru_victim() {
        // Find least recently used line
        for (int i = 0; i < BUFFER_LINES; i++) {
            if (!buffer_lines[i].valid) {
                return i; // Use empty line
            }
        }
        
        // All lines are valid, use LRU
        if (!lru_order.empty()) {
            return lru_order.back(); // Least recently used
        }
        
        return 0; // Fallback
    }
    
    uint32_t get_next_use_distance(uint32_t row_id) {
        auto it = row_future_accesses.find(row_id);
        if (it == row_future_accesses.end() || it->second.empty()) {
            return UINT32_MAX; // Never used again
        }
        
        // Find next access after current position
        for (int access_pos : it->second) {
            if (access_pos > current_access_index) {
                return access_pos - current_access_index;
            }
        }
        
        return UINT32_MAX; // No future access
    }
    
    void update_next_use_distances() {
        for (int i = 0; i < BUFFER_LINES; i++) {
            if (buffer_lines[i].valid) {
                buffer_lines[i].next_use_distance = get_next_use_distance(buffer_lines[i].row_id);
            }
        }
    }
    
    void update_lru_order(int buffer_idx) {
        // Remove from current position
        auto it = std::find(lru_order.begin(), lru_order.end(), buffer_idx);
        if (it != lru_order.end()) {
            lru_order.erase(it);
        }
        
        // Add to front (most recently used)
        lru_order.push_front(buffer_idx);
        
        // Maintain size limit
        while (lru_order.size() > BUFFER_LINES) {
            lru_order.pop_back();
        }
    }
    
    void update_access_tracking() {
        // Increment access index if we're following predicted sequence
        if (current_access_index < (int)predicted_access_sequence.size()) {
            current_access_index++;
            update_next_use_distances();
        }
    }
    
    uint32_t row_to_address(uint32_t row_id) {
        // Simple address mapping (in practice this would be more complex)
        return row_id * ELEMENTS_PER_LINE * BYTES_PER_ELEMENT;
    }
    
    double get_buffer_utilization() const {
        int valid_lines = 0;
        for (const auto& line : buffer_lines) {
            if (line.valid) valid_lines++;
        }
        return (double)valid_lines / BUFFER_LINES * 100.0;
    }
};

#endif // ROW_PREFETCHER_HPP
