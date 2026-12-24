#pragma once
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace q4_vision {

struct VisionConfig {
    int depth = 27;
    int hidden_size = 1152;
    int num_heads = 16;
    int head_dim = 72;
    int intermediate_size = 4304;
    int out_hidden_size = 2048;
    int patch_size = 16;
    int temporal_patch_size = 2;
    int spatial_merge_size = 2;
    int in_channels = 3;
    int num_position_embeddings = 2304;
    float rope_theta = 10000.0f;
};

class VisionEncoder {
public:
    explicit VisionEncoder(std::string model_dir, int device_id = 0);
    ~VisionEncoder();

    VisionEncoder(const VisionEncoder&) = delete;
    VisionEncoder& operator=(const VisionEncoder&) = delete;

    // Lazy-loads model.visual.* BF16 weights from safetensors on first call.
    bool ensure_loaded(std::string& err);
    bool is_loaded() const;
    const VisionConfig& config() const;

    // Encodes one image (grid_t=1) or video (grid_t>=1).
    // pixel_values_bf16: [grid_t * grid_h * grid_w * (3 * 2 * 16 * 16)] uint16_t (BF16)
    //   ordered in (t, block_row, block_col, in_row, in_col) spatial-merge order.
    // out_embeds_bf16: resized to [(grid_t * (grid_h/2) * (grid_w/2)) * out_hidden_size] BF16.
    bool encode(uint32_t grid_t, uint32_t grid_h, uint32_t grid_w,
                const uint16_t* pixel_values_bf16, size_t n_pixel_u16,
                std::vector<uint16_t>& out_embeds_bf16,
                std::string& err);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Background Unix-domain socket RPC server hosted inside q4_engine on `<ipc_sock>.vis`.
// Wire protocol (little-endian):
//   Req:  uint32_t magic (0x51345653 = "Q4VS"), uint32_t grid_t, uint32_t grid_h, uint32_t grid_w,
//         uint16_t pixel_values[grid_t * grid_h * grid_w * 1536]
//   Resp: uint32_t status (0=OK, non-zero=err), uint32_t n_vis, uint32_t out_dim, uint32_t err_len,
//         [if status==0: uint16_t embeds[n_vis * out_dim], else: char err[err_len]]
class VisionIpcServer {
public:
    VisionIpcServer(std::string model_dir, std::string sock_path, int device_id = 0, bool preload = false);
    ~VisionIpcServer();

    bool start(std::string& err);
    void stop();
    const std::string& sock_path() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace q4_vision
