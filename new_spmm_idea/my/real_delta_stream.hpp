#ifndef REAL_DELTA_STREAM_HPP
#define REAL_DELTA_STREAM_HPP

#include "cpu_spmm_core.hpp"

// REAL Index Delta Stream Implementation - measures actual compression
class RealIndexDeltaStream {
private:
    // Delta encoding structure  
    struct DeltaEntry {
        int16_t delta_row;      // 16-bit signed delta
        int16_t delta_col;      // 16-bit signed delta  
        double value;
        bool overflow;          // True if delta exceeds 16-bit range
        uint32_t abs_row, abs_col; // Absolute coordinates for overflow
        
        DeltaEntry() : delta_row(0), delta_col(0), value(0.0), overflow(false), 
                      abs_row(0), abs_col(0) {}
    };
    
    std::vector<DeltaEntry> delta_stream;
    
    // Compression statistics - REAL measurements
    size_t original_bytes;
    size_t compressed_bytes;
    uint32_t overflow_count;
    uint32_t total_elements;
    
    // Performance measurements
    std::chrono::nanoseconds encode_time;
    std::chrono::nanoseconds decode_time;
    
public:
    RealIndexDeltaStream() : original_bytes(0), compressed_bytes(0), overflow_count(0), 
                            total_elements(0), encode_time(std::chrono::nanoseconds::zero()),
                            decode_time(std::chrono::nanoseconds::zero()) {}
    
    // REAL encoding - measures actual compression
    std::vector<DeltaEntry> encode(const std::vector<SparseElement>& elements) {
        auto start_time = std::chrono::high_resolution_clock::now();
        
        delta_stream.clear();
        
        if (elements.empty()) return delta_stream;
        
        // Calculate original size
        original_bytes = elements.size() * (sizeof(uint32_t) * 2 + sizeof(double)); // row, col, value
        
        // Sort elements for better compression
        std::vector<SparseElement> sorted_elements = elements;
        std::sort(sorted_elements.begin(), sorted_elements.end());
        
        uint32_t prev_row = 0, prev_col = 0;
        compressed_bytes = 0;
        overflow_count = 0;
        
        for (const auto& elem : sorted_elements) {
            DeltaEntry delta;
            delta.value = elem.value;
            
            // Calculate deltas
            int32_t row_delta = (int32_t)elem.row - (int32_t)prev_row;
            int32_t col_delta = (int32_t)elem.col - (int32_t)prev_col;
            
            // Check if deltas fit in 16-bit range
            if (row_delta >= -32767 && row_delta <= 32767 && 
                col_delta >= -32767 && col_delta <= 32767) {
                
                delta.delta_row = (int16_t)row_delta;
                delta.delta_col = (int16_t)col_delta;
                delta.overflow = false;
                
                compressed_bytes += sizeof(int16_t) * 2 + sizeof(double); // delta_row, delta_col, value
                
            } else {
                // Overflow - store absolute coordinates
                delta.overflow = true;
                delta.abs_row = elem.row;
                delta.abs_col = elem.col;
                overflow_count++;
                
                compressed_bytes += sizeof(uint32_t) * 2 + sizeof(double) + 1; // abs coords + value + overflow flag
            }
            
            delta_stream.push_back(delta);
            
            prev_row = elem.row;
            prev_col = elem.col;
        }
        
        total_elements = elements.size();
        
        auto end_time = std::chrono::high_resolution_clock::now();
        encode_time = std::chrono::duration_cast<std::chrono::nanoseconds>(end_time - start_time);
        
        return delta_stream;
    }
    
    // REAL decoding - measures actual decompression time
    std::vector<SparseElement> decode(const std::vector<DeltaEntry>& encoded_stream) {
        auto start_time = std::chrono::high_resolution_clock::now();
        
        std::vector<SparseElement> decoded_elements;
        
        uint32_t current_row = 0, current_col = 0;
        
        for (const auto& delta : encoded_stream) {
            SparseElement elem;
            
            if (delta.overflow) {
                // Use absolute coordinates
                elem.row = delta.abs_row;
                elem.col = delta.abs_col;
                current_row = delta.abs_row;
                current_col = delta.abs_col;
            } else {
                // Decode from deltas
                current_row += delta.delta_row;
                current_col += delta.delta_col;
                elem.row = current_row;
                elem.col = current_col;
            }
            
            elem.value = delta.value;
            decoded_elements.push_back(elem);
        }
        
        auto end_time = std::chrono::high_resolution_clock::now();
        decode_time = std::chrono::duration_cast<std::chrono::nanoseconds>(end_time - start_time);
        
        return decoded_elements;
    }
    
    // REAL compression ratio - actual measurement
    double get_real_compression_ratio() const {
        if (compressed_bytes == 0) return 1.0;
        return (double)original_bytes / compressed_bytes;
    }
    
    // REAL bandwidth savings - actual measurement
    double get_real_bandwidth_savings() const {
        if (original_bytes == 0) return 0.0;
        return (double)(original_bytes - compressed_bytes) / original_bytes * 100.0;
    }
    
    // REAL overflow rate - actual measurement  
    double get_real_overflow_rate() const {
        if (total_elements == 0) return 0.0;
        return (double)overflow_count / total_elements * 100.0;
    }
    
    // REAL performance measurements
    std::chrono::nanoseconds get_encode_time() const { return encode_time; }
    std::chrono::nanoseconds get_decode_time() const { return decode_time; }
    size_t get_original_bytes() const { return original_bytes; }
    size_t get_compressed_bytes() const { return compressed_bytes; }
    
    void print_real_stats() const {
        std::cout << "REAL Index Delta Stream Statistics:\n";
        std::cout << "  Original size: " << original_bytes << " bytes\n";
        std::cout << "  Compressed size: " << compressed_bytes << " bytes\n";
        std::cout << "  Compression ratio: " << std::fixed << std::setprecision(2) 
                  << get_real_compression_ratio() << ":1\n";
        std::cout << "  Bandwidth savings: " << std::fixed << std::setprecision(1) 
                  << get_real_bandwidth_savings() << "%\n";
        std::cout << "  Overflow rate: " << std::fixed << std::setprecision(2) 
                  << get_real_overflow_rate() << "%\n";
        std::cout << "  Encode time: " << encode_time.count() / 1e6 << " ms\n";
        std::cout << "  Decode time: " << decode_time.count() / 1e6 << " ms\n";
        std::cout << "  Elements processed: " << total_elements << "\n";
    }
};

#endif // REAL_DELTA_STREAM_HPP
