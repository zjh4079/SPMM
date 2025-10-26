#ifndef RECONFIGURABLE_CACHE_HPP
#define RECONFIGURABLE_CACHE_HPP

#include "outerspace_simulator.hpp"

// Cache line structure
struct CacheLine {
    uint64_t tag;
    std::vector<double> data;
    bool valid;
    bool dirty;
    uint64_t last_access_cycle;
    
    CacheLine() : tag(0), valid(false), dirty(false), last_access_cycle(0) {
        data.resize(8); // 64B cache line / 8B per double = 8 elements
    }
};

// Cache bank - single-ported for OuterSPACE
class CacheBank : public OuterSpaceModule {
private:
    std::vector<std::vector<CacheLine>> cache_sets;
    int num_sets;
    int associativity;
    int block_size;
    bool is_scratchpad_mode;
    
    // MSHR (Miss Status Holding Registers)
    struct MSHR {
        uint64_t address;
        bool is_read;
        int cycles_remaining;
        bool valid;
        
        MSHR() : address(0), is_read(true), cycles_remaining(0), valid(false) {}
    };
    
    std::vector<MSHR> mshrs;
    int max_mshrs;
    
    // Statistics
    uint64_t cache_hits;
    uint64_t cache_misses;
    uint64_t scratchpad_accesses;
    
public:
    CacheBank(int size_kb, int ways, int max_mshr) 
        : OuterSpaceModule("CacheBank"), associativity(ways), block_size(64),
          is_scratchpad_mode(false), max_mshrs(max_mshr),
          cache_hits(0), cache_misses(0), scratchpad_accesses(0) {
        
        // Calculate number of sets
        int total_blocks = (size_kb * 1024) / block_size;
        num_sets = total_blocks / associativity;
        
        // Initialize cache sets
        cache_sets.resize(num_sets, std::vector<CacheLine>(associativity));
        
        // Initialize MSHRs
        mshrs.resize(max_mshrs);
        
        reset();
    }
    
    // Reconfigure between cache and scratchpad modes
    void reconfigure(bool scratchpad_mode) {
        is_scratchpad_mode = scratchpad_mode;
        
        if (scratchpad_mode) {
            // Power-gate tag arrays (simulation: just clear cache state)
            for (auto& set : cache_sets) {
                for (auto& line : set) {
                    line.valid = false;
                }
            }
        }
    }
    
    bool is_scratchpad() const { return is_scratchpad_mode; }
    
    // Cache/scratchpad access
    bool access(uint64_t address, std::vector<double>& data, bool is_read) {
        if (is_scratchpad_mode) {
            return scratchpad_access(address, data, is_read);
        } else {
            return cache_access(address, data, is_read);
        }
    }
    
    // Check if access would hit
    bool would_hit(uint64_t address) const {
        if (is_scratchpad_mode) {
            // Scratchpad always "hits" if data is there
            return true;
        } else {
            uint64_t tag = address / block_size;
            int set_idx = (address / block_size) % num_sets;
            
            for (const auto& line : cache_sets[set_idx]) {
                if (line.valid && line.tag == tag) {
                    return true;
                }
            }
            return false;
        }
    }
    
    void clock_update() override {
        cycle_count++;
        
        // Update MSHRs
        for (auto& mshr : mshrs) {
            if (mshr.valid && mshr.cycles_remaining > 0) {
                mshr.cycles_remaining--;
            }
        }
    }
    
    void clock_apply() override {
        // Apply pipeline registers
    }
    
    void reset() override {
        // Clear cache lines
        for (auto& set : cache_sets) {
            for (auto& line : set) {
                line = CacheLine();
            }
        }
        
        // Clear MSHRs
        for (auto& mshr : mshrs) {
            mshr = MSHR();
        }
        
        is_scratchpad_mode = false;
        cache_hits = cache_misses = scratchpad_accesses = 0;
        cycle_count = 0;
    }
    
    void print_stats() const override {
        OuterSpaceModule::print_stats();
        std::cout << "  Mode: " << (is_scratchpad_mode ? "Scratchpad" : "Cache") << std::endl;
        std::cout << "  Cache Hits: " << cache_hits << std::endl;
        std::cout << "  Cache Misses: " << cache_misses << std::endl;
        std::cout << "  Scratchpad Accesses: " << scratchpad_accesses << std::endl;
        
        if (cache_hits + cache_misses > 0) {
            double hit_rate = (double)cache_hits / (cache_hits + cache_misses) * 100.0;
            std::cout << "  Hit Rate: " << hit_rate << "%" << std::endl;
        }
    }
    
private:
    bool cache_access(uint64_t address, std::vector<double>& data, bool is_read) {
        uint64_t tag = address / block_size;
        int set_idx = (address / block_size) % num_sets;
        
        // Check for hit
        for (auto& line : cache_sets[set_idx]) {
            if (line.valid && line.tag == tag) {
                // Cache hit
                if (is_read) {
                    data = line.data;
                } else {
                    line.data = data;
                    line.dirty = true;
                }
                
                line.last_access_cycle = cycle_count;
                cache_hits++;
                return true;
            }
        }
        
        // Cache miss - need to allocate MSHR
        cache_misses++;
        return allocate_mshr(address, is_read);
    }
    
    bool scratchpad_access(uint64_t address, std::vector<double>& data, bool is_read) {
        // Scratchpad access - always single cycle
        scratchpad_accesses++;
        
        // Use cache storage as scratchpad (simplified)
        uint64_t tag = address / block_size;
        int set_idx = (address / block_size) % num_sets;
        int way = 0; // Use first way for scratchpad
        
        auto& line = cache_sets[set_idx][way];
        
        if (is_read) {
            data = line.data;
        } else {
            line.data = data;
            line.tag = tag;
            line.valid = true;
        }
        
        return true;
    }
    
    bool allocate_mshr(uint64_t address, bool is_read) {
        // Find free MSHR
        for (auto& mshr : mshrs) {
            if (!mshr.valid) {
                mshr.address = address;
                mshr.is_read = is_read;
                mshr.cycles_remaining = 100; // Simplified latency
                mshr.valid = true;
                return true;
            }
        }
        
        return false; // No free MSHRs
    }
    
    int find_lru_way(int set_idx) {
        int lru_way = 0;
        uint64_t oldest_access = cache_sets[set_idx][0].last_access_cycle;
        
        for (int way = 1; way < associativity; way++) {
            if (cache_sets[set_idx][way].last_access_cycle < oldest_access) {
                oldest_access = cache_sets[set_idx][way].last_access_cycle;
                lru_way = way;
            }
        }
        
        return lru_way;
    }
};

// Reconfigurable Cache - consists of multiple cache banks
class ReconfigurableCache : public OuterSpaceModule {
private:
    std::vector<std::unique_ptr<CacheBank>> cache_banks;
    int num_banks;
    int num_read_write_ports;
    int num_memory_ports;
    
    // Port arbitration
    std::vector<bool> port_busy;
    std::queue<std::pair<int, uint64_t>> pending_requests; // (pe_id, address)
    
    // Configuration state
    bool is_shared_mode;  // true = shared cache, false = private scratchpads
    
public:
    ReconfigurableCache(int banks = 16, int rw_ports = OuterSpaceConfig::L0_CACHE_PORTS) 
        : OuterSpaceModule("ReconfigurableCache"), num_banks(banks), 
          num_read_write_ports(rw_ports), num_memory_ports(4), is_shared_mode(true) {
        
        // Create cache banks
        for (int i = 0; i < num_banks; i++) {
            cache_banks.push_back(std::make_unique<CacheBank>(
                OuterSpaceConfig::L0_CACHE_SIZE_KB / num_banks,  // Distribute size across banks
                OuterSpaceConfig::L0_CACHE_WAYS,
                OuterSpaceConfig::L0_CACHE_MSHRS / num_banks     // Distribute MSHRs
            ));
        }
        
        port_busy.resize(num_read_write_ports, false);
        reset();
    }
    
    // Reconfigure for multiply vs merge phase
    void reconfigure_for_phase(bool multiply_phase) {
        is_shared_mode = multiply_phase;
        
        // Reconfigure banks
        for (auto& bank : cache_banks) {
            bank->reconfigure(!multiply_phase);  // Scratchpad for merge phase
        }
    }
    
    // Access cache/scratchpad
    bool access(int pe_id, uint64_t address, std::vector<double>& data, bool is_read) {
        // Find available port
        int port_id = find_available_port();
        if (port_id < 0) return false;
        
        port_busy[port_id] = true;
        
        // Determine which bank to access
        int bank_id = get_bank_id(pe_id, address);
        
        // Access the bank
        bool success = cache_banks[bank_id]->access(address, data, is_read);
        
        return success;
    }
    
    bool is_shared() const { return is_shared_mode; }
    
    double get_hit_rate() const {
        uint64_t total_hits = 0, total_misses = 0;
        
        for (const auto& bank : cache_banks) {
            // We'd need to expose these stats from CacheBank
            // For now, simplified
        }
        
        if (total_hits + total_misses == 0) return 1.0;
        return (double)total_hits / (total_hits + total_misses);
    }
    
    void clock_update() override {
        cycle_count++;
        
        // Update all cache banks
        for (auto& bank : cache_banks) {
            bank->clock_update();
        }
        
        // Clear port busy flags (single cycle access)
        std::fill(port_busy.begin(), port_busy.end(), false);
        
        // Process pending requests
        process_pending_requests();
    }
    
    void clock_apply() override {
        for (auto& bank : cache_banks) {
            bank->clock_apply();
        }
    }
    
    void reset() override {
        for (auto& bank : cache_banks) {
            bank->reset();
        }
        
        std::fill(port_busy.begin(), port_busy.end(), false);
        
        while (!pending_requests.empty()) {
            pending_requests.pop();
        }
        
        is_shared_mode = true;
        cycle_count = 0;
    }
    
    void print_stats() const override {
        OuterSpaceModule::print_stats();
        std::cout << "  Mode: " << (is_shared_mode ? "Shared Cache" : "Private Scratchpads") << std::endl;
        std::cout << "  Banks: " << num_banks << std::endl;
        std::cout << "  R/W Ports: " << num_read_write_ports << std::endl;
        std::cout << "  Memory Ports: " << num_memory_ports << std::endl;
        
        // Print individual bank stats (sample)
        std::cout << "  Sample Bank Stats:" << std::endl;
        if (!cache_banks.empty()) {
            cache_banks[0]->print_stats();
        }
    }
    
private:
    int find_available_port() {
        for (int i = 0; i < num_read_write_ports; i++) {
            if (!port_busy[i]) {
                return i;
            }
        }
        return -1; // No available ports
    }
    
    int get_bank_id(int pe_id, uint64_t address) {
        if (is_shared_mode) {
            // Shared mode: distribute by address
            return (address / 64) % num_banks;
        } else {
            // Scratchpad mode: each PE gets dedicated banks
            return pe_id % num_banks;
        }
    }
    
    void process_pending_requests() {
        // Process any pending port arbitration requests
        // Simplified for now
    }
};

// Crossbar switch for interconnecting PEs and caches
class CrossbarSwitch : public OuterSpaceModule {
private:
    int input_ports;
    int output_ports;
    
    // Switch matrix - tracks connections
    std::vector<std::vector<bool>> switch_matrix;
    
    // Port usage tracking
    std::vector<bool> input_port_busy;
    std::vector<bool> output_port_busy;
    
    // Transfer tracking
    struct Transfer {
        int src_port;
        int dst_port;
        uint64_t address;
        std::vector<double> data;
        bool is_read;
        int pe_id;
        
        Transfer(int src, int dst, uint64_t addr, bool read, int pe)
            : src_port(src), dst_port(dst), address(addr), is_read(read), pe_id(pe) {}
    };
    
    std::queue<Transfer> active_transfers;
    
    // Performance counters
    uint64_t transfers_completed;
    uint64_t port_conflicts;
    
public:
    CrossbarSwitch(int in_ports, int out_ports, const std::string& name = "CrossbarSwitch") 
        : OuterSpaceModule(name), input_ports(in_ports), output_ports(out_ports),
          transfers_completed(0), port_conflicts(0) {
        
        // Initialize switch matrix
        switch_matrix.resize(input_ports, std::vector<bool>(output_ports, false));
        
        input_port_busy.resize(input_ports, false);
        output_port_busy.resize(output_ports, false);
        
        reset();
    }
    
    // Request a transfer through the crossbar
    bool request_transfer(int src_port, int dst_port, uint64_t address, 
                         const std::vector<double>& data, bool is_read, int pe_id) {
        
        if (src_port >= input_ports || dst_port >= output_ports) return false;
        
        // Check port availability
        if (input_port_busy[src_port] || output_port_busy[dst_port]) {
            port_conflicts++;
            return false;
        }
        
        // Create transfer
        Transfer transfer(src_port, dst_port, address, is_read, pe_id);
        transfer.data = data;
        
        active_transfers.push(transfer);
        
        // Mark ports as busy
        input_port_busy[src_port] = true;
        output_port_busy[dst_port] = true;
        
        return true;
    }
    
    // Get completed transfers
    std::vector<Transfer> get_completed_transfers() {
        std::vector<Transfer> completed;
        
        // For simulation, transfers complete in one cycle
        while (!active_transfers.empty()) {
            completed.push_back(active_transfers.front());
            active_transfers.pop();
            transfers_completed++;
        }
        
        return completed;
    }
    
    double get_utilization() const {
        if (cycle_count == 0) return 0.0;
        return (double)transfers_completed / cycle_count * 100.0;
    }
    
    void clock_update() override {
        cycle_count++;
        
        // Process active transfers (simplified - single cycle)
        // In real implementation, this would model switching latency
        
        // Clear port busy flags for next cycle
        std::fill(input_port_busy.begin(), input_port_busy.end(), false);
        std::fill(output_port_busy.begin(), output_port_busy.end(), false);
    }
    
    void clock_apply() override {
        // Apply pipeline registers for transfer state
    }
    
    void reset() override {
        // Clear switch matrix
        for (auto& row : switch_matrix) {
            std::fill(row.begin(), row.end(), false);
        }
        
        std::fill(input_port_busy.begin(), input_port_busy.end(), false);
        std::fill(output_port_busy.begin(), output_port_busy.end(), false);
        
        while (!active_transfers.empty()) {
            active_transfers.pop();
        }
        
        transfers_completed = 0;
        port_conflicts = 0;
        cycle_count = 0;
    }
    
    void print_stats() const override {
        OuterSpaceModule::print_stats();
        std::cout << "  Input Ports: " << input_ports << std::endl;
        std::cout << "  Output Ports: " << output_ports << std::endl;
        std::cout << "  Transfers Completed: " << transfers_completed << std::endl;
        std::cout << "  Port Conflicts: " << port_conflicts << std::endl;
        std::cout << "  Utilization: " << get_utilization() << "%" << std::endl;
    }
};

// HBM Memory Controller
class HBMController : public OuterSpaceModule {
private:
    int num_channels;
    int bandwidth_mb_per_s_per_channel;
    
    // Channel state
    struct MemoryChannel {
        std::queue<OutstandingRequest> pending_requests;
        bool busy;
        uint64_t bytes_transferred;
        
        MemoryChannel() : busy(false), bytes_transferred(0) {}
    };
    
    std::vector<MemoryChannel> channels;
    
    // Global memory storage (simplified)
    std::unordered_map<uint64_t, std::vector<double>> memory_storage;
    
    // Performance tracking
    uint64_t total_reads;
    uint64_t total_writes;
    uint64_t total_bytes_transferred;
    
public:
    HBMController() : OuterSpaceModule("HBMController"),
                     num_channels(OuterSpaceConfig::HBM_CHANNELS),
                     bandwidth_mb_per_s_per_channel(OuterSpaceConfig::HBM_BANDWIDTH_MB_PER_S),
                     total_reads(0), total_writes(0), total_bytes_transferred(0) {
        
        channels.resize(num_channels);
        reset();
    }
    
    // Issue memory request
    bool issue_request(uint64_t address, bool is_read, int pe_id) {
        // Select channel based on address
        int channel_id = (address / 64) % num_channels;
        
        if (channels[channel_id].pending_requests.size() >= 16) {
            return false; // Channel busy
        }
        
        int latency = OuterSpaceConfig::HBM_ACCESS_LATENCY_NS_MIN;
        channels[channel_id].pending_requests.emplace(address, is_read, latency, pe_id, 0);
        
        if (is_read) {
            total_reads++;
        } else {
            total_writes++;
        }
        
        return true;
    }
    
    // Get completed requests from all channels
    std::vector<OutstandingRequest> get_completed_requests() {
        std::vector<OutstandingRequest> completed;
        
        for (auto& channel : channels) {
            while (!channel.pending_requests.empty() && 
                   channel.pending_requests.front().latency_remaining <= 0) {
                
                auto req = channel.pending_requests.front();
                channel.pending_requests.pop();
                
                // Simulate memory access
                if (req.is_read) {
                    auto it = memory_storage.find(req.address);
                    if (it != memory_storage.end()) {
                        req.data = it->second;
                    } else {
                        req.data.resize(8, 1.0); // Default data
                    }
                } else {
                    memory_storage[req.address] = req.data;
                }
                
                completed.push_back(req);
                channel.bytes_transferred += 64;
                total_bytes_transferred += 64;
            }
        }
        
        return completed;
    }
    
    double get_bandwidth_utilization() const {
        if (cycle_count == 0) return 0.0;
        
        double theoretical_bandwidth = num_channels * bandwidth_mb_per_s_per_channel * 1024 * 1024; // bytes/s
        double actual_bandwidth = (double)total_bytes_transferred / cycle_count; // Simplified
        
        return std::min(100.0, actual_bandwidth / theoretical_bandwidth * 100.0);
    }
    
    void clock_update() override {
        cycle_count++;
        
        // Update all channels
        for (auto& channel : channels) {
            if (!channel.pending_requests.empty()) {
                channel.pending_requests.front().latency_remaining--;
            }
        }
    }
    
    void clock_apply() override {
        // Apply pipeline registers
    }
    
    void reset() override {
        for (auto& channel : channels) {
            while (!channel.pending_requests.empty()) {
                channel.pending_requests.pop();
            }
            channel.busy = false;
            channel.bytes_transferred = 0;
        }
        
        memory_storage.clear();
        total_reads = total_writes = total_bytes_transferred = 0;
        cycle_count = 0;
    }
    
    void print_stats() const override {
        OuterSpaceModule::print_stats();
        std::cout << "  Channels: " << num_channels << std::endl;
        std::cout << "  Bandwidth per Channel: " << bandwidth_mb_per_s_per_channel << " MB/s" << std::endl;
        std::cout << "  Total Reads: " << total_reads << std::endl;
        std::cout << "  Total Writes: " << total_writes << std::endl;
        std::cout << "  Bandwidth Utilization: " << get_bandwidth_utilization() << "%" << std::endl;
        std::cout << "  Total Data Transferred: " << total_bytes_transferred / (1024*1024) << " MB" << std::endl;
    }
};

#endif // RECONFIGURABLE_CACHE_HPP
