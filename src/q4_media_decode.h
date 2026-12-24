#pragma once
// Native zero-Python C++17 image & video decoding + Qwen4 smart_resize/bicubic/patchify.
// Supports PNG, JPEG, BMP, GIF (static + animated multi-frame), TGA, PSD, HDR, PNM natively
// via vendored public-domain stb_image.h, WebP via optional dlopen("libwebp.so.7"),
// and MP4/WebM/MOV/MKV via optional ffmpeg subprocess (no shell, fork+execvp).

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fcntl.h>
#include <fstream>
#include <string>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

#define STB_IMAGE_IMPLEMENTATION
#define STBI_NO_STDIO
#include "third_party/stb_image.h"

namespace q4_media {

struct RgbFrame {
    int w = 0;
    int h = 0;
    std::vector<uint8_t> rgb;  // size = w * h * 3
    double timestamp_s = 0.0;
};

struct PreprocessedVisual {
    uint32_t grid_t = 0;
    uint32_t grid_h = 0;
    uint32_t grid_w = 0;
    std::vector<uint16_t> pixel_values_bf16;  // [grid_t * grid_h * grid_w * 1536]
    std::vector<double> pair_timestamps_s;    // size = grid_t (for videos)
    uint64_t content_hash = 1;
};

static inline uint64_t fnv1a64(const void* data, size_t len) {
    const uint8_t* p = reinterpret_cast<const uint8_t*>(data);
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < len; ++i) {
        h ^= p[i];
        h *= 1099511628211ULL;
    }
    return h | 1ULL;
}

static inline uint16_t float_to_bf16_rne(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    if ((u & 0x7f800000u) == 0x7f800000u && (u & 0x007fffffu) != 0) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

static bool base64_decode(const std::string& in, std::vector<uint8_t>& out) {
    static const int8_t T[256] = {
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,62,-1,63,
        52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-2,-1,-1,
        -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,
        15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,63,
        -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,
        41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1
    };
    out.clear();
    out.reserve((in.size() * 3) / 4);
    uint32_t val = 0;
    int valb = -8;
    for (unsigned char c : in) {
        if (c == ' ' || c == '\t' || c == '\r' || c == '\n') continue;
        int8_t d = T[c];
        if (d == -2) break;  // '=' padding
        if (d < 0) return false;
        val = (val << 6) | static_cast<uint32_t>(d);
        valb += 6;
        if (valb >= 0) {
            out.push_back(static_cast<uint8_t>((val >> valb) & 0xFFu));
            valb -= 8;
        }
    }
    return !out.empty();
}

static bool run_capture_stdout(const std::vector<std::string>& argv_s,
                               std::vector<uint8_t>& out,
                               size_t max_bytes,
                               std::string& err) {
    int pipefd[2];
    if (::pipe(pipefd) != 0) { err = "pipe() failed"; return false; }
    pid_t pid = ::fork();
    if (pid < 0) {
        ::close(pipefd[0]); ::close(pipefd[1]);
        err = "fork() failed";
        return false;
    }
    if (pid == 0) {
        ::close(pipefd[0]);
        ::dup2(pipefd[1], STDOUT_FILENO);
        int devnull = ::open("/dev/null", O_WRONLY);
        if (devnull >= 0) { ::dup2(devnull, STDERR_FILENO); ::close(devnull); }
        ::close(pipefd[1]);
        std::vector<char*> av;
        av.reserve(argv_s.size() + 1);
        for (const auto& s : argv_s) av.push_back(const_cast<char*>(s.c_str()));
        av.push_back(nullptr);
        ::execvp(av[0], av.data());
        ::_exit(127);
    }
    ::close(pipefd[1]);
    out.clear();
    uint8_t buf[65536];
    bool truncated = false;
    while (true) {
        ssize_t r = ::read(pipefd[0], buf, sizeof(buf));
        if (r <= 0) break;
        if (out.size() + static_cast<size_t>(r) > max_bytes) {
            truncated = true;
            break;
        }
        out.insert(out.end(), buf, buf + r);
    }
    ::close(pipefd[0]);
    int status = 0;
    ::waitpid(pid, &status, 0);
    if (truncated) { err = "media download/decode exceeded size limit"; return false; }
    if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
        err = argv_s[0] + " exited with code " + std::to_string(WIFEXITED(status) ? WEXITSTATUS(status) : -1);
        return false;
    }
    return true;
}

static bool load_media_bytes(const std::string& src_in, std::vector<uint8_t>& out, std::string& err) {
    // Trim ASCII whitespace
    size_t a = 0, b = src_in.size();
    while (a < b && (src_in[a] == ' ' || src_in[a] == '\t' || src_in[a] == '\r' || src_in[a] == '\n')) ++a;
    while (b > a && (src_in[b - 1] == ' ' || src_in[b - 1] == '\t' || src_in[b - 1] == '\r' || src_in[b - 1] == '\n')) --b;
    std::string s = src_in.substr(a, b - a);
    if (s.empty()) { err = "empty media source"; return false; }

    if (s.rfind("data:", 0) == 0) {
        size_t comma = s.find(',');
        if (comma == std::string::npos) { err = "invalid data: URI"; return false; }
        std::string hdr = s.substr(0, comma);
        std::string body = s.substr(comma + 1);
        if (hdr.find(";base64") != std::string::npos) {
            if (!base64_decode(body, out)) { err = "invalid base64 data URI"; return false; }
            return true;
        }
        out.assign(body.begin(), body.end());
        return !out.empty();
    }
    if (s.rfind("file://", 0) == 0) {
        std::string path = s.substr(7);
        std::ifstream f(path, std::ios::binary | std::ios::ate);
        if (!f) { err = "cannot open file: " + path; return false; }
        std::streamsize sz = f.tellg();
        if (sz <= 0 || sz > (128LL << 20)) { err = "invalid file size: " + path; return false; }
        f.seekg(0);
        out.resize(static_cast<size_t>(sz));
        f.read(reinterpret_cast<char*>(out.data()), sz);
        return static_cast<bool>(f);
    }
    if (s.rfind("http://", 0) == 0 || s.rfind("https://", 0) == 0) {
        return run_capture_stdout(
            {"curl", "-fsSL", "--max-time", "15", "--max-filesize", "104857600",
             "-A", "ALDRISE-Qwen4/1.0", "--", s},
            out, 104857600ULL, err);
    }
    // Check if local file path
    {
        std::ifstream f(s, std::ios::binary | std::ios::ate);
        if (f) {
            std::streamsize sz = f.tellg();
            if (sz > 0 && sz <= (128LL << 20)) {
                f.seekg(0);
                out.resize(static_cast<size_t>(sz));
                f.read(reinterpret_cast<char*>(out.data()), sz);
                if (f) return true;
            }
        }
    }
    // Fallback: raw base64
    if (base64_decode(s, out)) return true;
    err = "unsupported or unreadable media source";
    return false;
}

static bool try_decode_webp_rgb(const uint8_t* data, size_t len, RgbFrame& out) {
    if (len < 16 || std::memcmp(data, "RIFF", 4) != 0 || std::memcmp(data + 8, "WEBP", 4) != 0) {
        return false;
    }
    using WebPDecodeRGBFn = uint8_t* (*)(const uint8_t*, size_t, int*, int*);
    using WebPFreeFn = void (*)(void*);
    static WebPDecodeRGBFn fn_dec = nullptr;
    static WebPFreeFn fn_free = nullptr;
    static bool init = false;
    if (!init) {
        init = true;
        void* h = ::dlopen("libwebp.so.7", RTLD_LAZY);
        if (!h) h = ::dlopen("libwebp.so.6", RTLD_LAZY);
        if (!h) h = ::dlopen("libwebp.so", RTLD_LAZY);
        if (h) {
            fn_dec = reinterpret_cast<WebPDecodeRGBFn>(::dlsym(h, "WebPDecodeRGB"));
            fn_free = reinterpret_cast<WebPFreeFn>(::dlsym(h, "WebPFree"));
        }
    }
    if (!fn_dec) return false;
    int w = 0, h = 0;
    uint8_t* rgb = fn_dec(data, len, &w, &h);
    if (!rgb || w <= 0 || h <= 0) return false;
    out.w = w;
    out.h = h;
    out.rgb.assign(rgb, rgb + static_cast<size_t>(w) * h * 3);
    if (fn_free) fn_free(rgb);
    else std::free(rgb);
    return true;
}

static bool decode_image_bytes_rgb(const uint8_t* data, size_t len, RgbFrame& out, std::string& err) {
    if (len == 0 || len > (128ULL << 20)) { err = "invalid image byte length"; return false; }
    if (try_decode_webp_rgb(data, len, out)) return true;
    int w = 0, h = 0, comp = 0;
    unsigned char* px = stbi_load_from_memory(data, static_cast<int>(len), &w, &h, &comp, 3);
    if (!px || w <= 0 || h <= 0) {
        err = std::string("image decode failed: ") + (stbi_failure_reason() ? stbi_failure_reason() : "unknown");
        return false;
    }
    out.w = w;
    out.h = h;
    out.rgb.assign(px, px + static_cast<size_t>(w) * h * 3);
    stbi_image_free(px);
    return true;
}

static bool decode_video_bytes_rgb(const uint8_t* data, size_t len, float target_fps,
                                   std::vector<RgbFrame>& frames, std::string& err) {
    frames.clear();
    if (len < 6) { err = "video payload too small"; return false; }
    // 1. Native zero-dependency Animated GIF decoder via stb_image!
    if (std::memcmp(data, "GIF87a", 6) == 0 || std::memcmp(data, "GIF89a", 6) == 0) {
        int* delays_ms = nullptr;
        int w = 0, h = 0, z = 0, comp = 0;
        unsigned char* all = stbi_load_gif_from_memory(
            data, static_cast<int>(len), &delays_ms, &w, &h, &z, &comp, 3);
        if (all && w > 0 && h > 0 && z > 0) {
            const size_t stride = static_cast<size_t>(w) * h * 3;
            std::vector<double> t_end(static_cast<size_t>(z));
            double t_acc = 0.0;
            for (int i = 0; i < z; ++i) {
                int dms = (delays_ms && delays_ms[i] > 0) ? delays_ms[i] : 100;
                t_acc += double(dms) * 0.001;
                t_end[static_cast<size_t>(i)] = t_acc;
            }
            if (z == 1 || t_acc <= 1e-6) {
                RgbFrame fr;
                fr.w = w;
                fr.h = h;
                fr.timestamp_s = 0.0;
                fr.rgb.assign(all, all + stride);
                frames.push_back(std::move(fr));
            } else {
                // Uniformly resample GIF along its delay timeline at target_fps (default 2.0 fps)
                // so variable-delay/deduplicated GIF frames align cleanly with temporal_patch_size=2.
                double fps = (target_fps > 0.05f && target_fps <= 30.0f) ? double(target_fps) : 2.0;
                int n_samp = std::max(2, std::min(64, static_cast<int>(std::llround(t_acc * fps))));
                if (n_samp & 1) n_samp = std::min(64, n_samp + 1);
                const double dt = t_acc / double(n_samp);
                int cur = 0;
                for (int k = 0; k < n_samp; ++k) {
                    const double ts = double(k) * dt;
                    const double t_lookup = (double(k) + 0.25) * dt;
                    while (cur + 1 < z && t_end[static_cast<size_t>(cur)] <= t_lookup) ++cur;
                    RgbFrame fr;
                    fr.w = w;
                    fr.h = h;
                    fr.timestamp_s = ts;
                    fr.rgb.assign(all + static_cast<size_t>(cur) * stride,
                                  all + static_cast<size_t>(cur + 1) * stride);
                    frames.push_back(std::move(fr));
                }
            }
            stbi_image_free(all);
            if (delays_ms) std::free(delays_ms);
            return !frames.empty();
        }
        if (all) stbi_image_free(all);
        if (delays_ms) std::free(delays_ms);
    }

    // 2. MP4 / WebM / MOV / MKV / AVI via ffmpeg (if installed on host)
    char tmpl[] = "/tmp/q4_vid_XXXXXX";
    int tfd = ::mkstemp(tmpl);
    if (tfd < 0) { err = "mkstemp failed for video decode"; return false; }
    size_t written = 0;
    while (written < len) {
        ssize_t w = ::write(tfd, data + written, len - written);
        if (w <= 0) break;
        written += static_cast<size_t>(w);
    }
    ::close(tfd);
    if (written != len) { ::unlink(tmpl); err = "failed writing temp video"; return false; }

    float fps = (target_fps > 0.05f && target_fps <= 30.0f) ? target_fps : 2.0f;
    // Probe resolution with ffprobe first
    std::vector<uint8_t> probe_out;
    std::string perr;
    if (!run_capture_stdout(
            {"ffprobe", "-v", "error", "-select_streams", "v:0",
             "-show_entries", "stream=width,height", "-of", "csv=s=x:p=0", tmpl},
            probe_out, 4096, perr)) {
        ::unlink(tmpl);
        err = "video container decode requires ffmpeg/ffprobe (or send animated GIF / frame array): " + perr;
        return false;
    }
    std::string dims(probe_out.begin(), probe_out.end());
    int vw = 0, vh = 0;
    if (std::sscanf(dims.c_str(), "%dx%d", &vw, &vh) != 2 || vw <= 0 || vh <= 0 || vw > 8192 || vh > 8192) {
        ::unlink(tmpl);
        err = "ffprobe returned invalid video dimensions";
        return false;
    }
    char vf_arg[64];
    std::snprintf(vf_arg, sizeof(vf_arg), "fps=%.3f", fps);
    std::vector<uint8_t> raw_rgb;
    std::string ferr;
    bool ok = run_capture_stdout(
        {"ffmpeg", "-hide_banner", "-loglevel", "error", "-i", tmpl,
         "-vf", vf_arg, "-frames:v", "64", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"},
        raw_rgb, 512ULL << 20, ferr);
    ::unlink(tmpl);
    if (!ok || raw_rgb.empty()) {
        err = "ffmpeg frame decode failed: " + ferr;
        return false;
    }
    const size_t fbytes = static_cast<size_t>(vw) * vh * 3;
    const size_t nf = raw_rgb.size() / fbytes;
    if (nf == 0) { err = "ffmpeg extracted 0 video frames"; return false; }
    frames.reserve(nf);
    for (size_t i = 0; i < nf; ++i) {
        RgbFrame fr;
        fr.w = vw;
        fr.h = vh;
        fr.timestamp_s = double(i) / double(fps);
        fr.rgb.assign(raw_rgb.begin() + static_cast<ptrdiff_t>(i * fbytes),
                      raw_rgb.begin() + static_cast<ptrdiff_t>((i + 1) * fbytes));
        frames.push_back(std::move(fr));
    }
    return true;
}

// Exact Qwen2VL / Qwen4 smart_resize
static void smart_resize(int h, int w, int factor, int64_t min_pixels, int64_t max_pixels,
                         int& out_h, int& out_w) {
    if (h < 1) h = 1;
    if (w < 1) w = 1;
    int h_bar = std::max(factor, static_cast<int>(std::llround(double(h) / factor)) * factor);
    int w_bar = std::max(factor, static_cast<int>(std::llround(double(w) / factor)) * factor);
    if (int64_t(h_bar) * w_bar > max_pixels) {
        double beta = std::sqrt((double(h) * double(w)) / double(max_pixels));
        h_bar = std::max(factor, static_cast<int>(std::floor(double(h) / beta / factor)) * factor);
        w_bar = std::max(factor, static_cast<int>(std::floor(double(w) / beta / factor)) * factor);
    } else if (int64_t(h_bar) * w_bar < min_pixels) {
        double beta = std::sqrt(double(min_pixels) / (double(h) * double(w)));
        h_bar = std::max(factor, static_cast<int>(std::ceil(double(h) * beta / factor)) * factor);
        w_bar = std::max(factor, static_cast<int>(std::ceil(double(w) * beta / factor)) * factor);
    }
    out_h = h_bar;
    out_w = w_bar;
}

static inline float cubic_keys_weight(float x) {
    // Keys bicubic kernel with a = -0.75 (matches PyTorch/PIL BICUBIC)
    x = std::fabs(x);
    constexpr float a = -0.75f;
    if (x <= 1.0f) return ((a + 2.0f) * x - (a + 3.0f)) * x * x + 1.0f;
    if (x < 2.0f) return (((a * x - 5.0f * a) * x + 8.0f * a) * x - 4.0f * a);
    return 0.0f;
}

// Separable bicubic resize RGB888 -> float32 normalized [-1, 1] [3, dst_h, dst_w]
static void resize_bicubic_norm_chw(const RgbFrame& src, int dst_h, int dst_w, std::vector<float>& out_chw) {
    out_chw.resize(static_cast<size_t>(3) * dst_h * dst_w);
    if (src.w == dst_w && src.h == dst_h) {
        const size_t hw = static_cast<size_t>(dst_h) * dst_w;
        for (size_t i = 0; i < hw; ++i) {
            out_chw[0 * hw + i] = float(src.rgb[3 * i + 0]) * (1.0f / 127.5f) - 1.0f;
            out_chw[1 * hw + i] = float(src.rgb[3 * i + 1]) * (1.0f / 127.5f) - 1.0f;
            out_chw[2 * hw + i] = float(src.rgb[3 * i + 2]) * (1.0f / 127.5f) - 1.0f;
        }
        return;
    }
    // Horizontal pass: [src.h, dst_w, 3]
    std::vector<float> tmp(static_cast<size_t>(src.h) * dst_w * 3);
    const float sx = float(src.w) / float(dst_w);
    const float sy = float(src.h) / float(dst_h);
    const float fx = std::max(1.0f, sx);
    const float fy = std::max(1.0f, sy);
    const int rx = static_cast<int>(std::ceil(2.0f * fx));
    const int ry = static_cast<int>(std::ceil(2.0f * fy));

    std::vector<int> ix_start(dst_w), ix_len(dst_w);
    std::vector<float> wx_all;
    wx_all.reserve(static_cast<size_t>(dst_w) * (2 * rx + 2));
    std::vector<int> wx_off(dst_w);
    for (int x = 0; x < dst_w; ++x) {
        float cx = (float(x) + 0.5f) * sx - 0.5f;
        int left = static_cast<int>(std::floor(cx)) - rx;
        int right = static_cast<int>(std::floor(cx)) + rx + 1;
        ix_start[x] = left;
        ix_len[x] = right - left + 1;
        wx_off[x] = static_cast<int>(wx_all.size());
        float wsum = 0.0f;
        for (int k = left; k <= right; ++k) {
            float w = cubic_keys_weight((cx - float(k)) / fx);
            wx_all.push_back(w);
            wsum += w;
        }
        if (wsum != 0.0f) {
            for (int j = 0; j < ix_len[x]; ++j) wx_all[wx_off[x] + j] /= wsum;
        }
    }
    for (int y = 0; y < src.h; ++y) {
        const uint8_t* srow = src.rgb.data() + static_cast<size_t>(y) * src.w * 3;
        float* drow = tmp.data() + static_cast<size_t>(y) * dst_w * 3;
        for (int x = 0; x < dst_w; ++x) {
            float r0 = 0.0f, g0 = 0.0f, b0 = 0.0f;
            int left = ix_start[x], n = ix_len[x], off = wx_off[x];
            for (int j = 0; j < n; ++j) {
                int sx_i = std::min(std::max(left + j, 0), src.w - 1);
                float w = wx_all[off + j];
                r0 += w * float(srow[3 * sx_i + 0]);
                g0 += w * float(srow[3 * sx_i + 1]);
                b0 += w * float(srow[3 * sx_i + 2]);
            }
            drow[3 * x + 0] = r0;
            drow[3 * x + 1] = g0;
            drow[3 * x + 2] = b0;
        }
    }

    // Vertical pass -> CHW normalized [-1, 1]
    const size_t hw = static_cast<size_t>(dst_h) * dst_w;
    std::vector<float> wy(2 * ry + 4);
    for (int y = 0; y < dst_h; ++y) {
        float cy = (float(y) + 0.5f) * sy - 0.5f;
        int top = static_cast<int>(std::floor(cy)) - ry;
        int bot = static_cast<int>(std::floor(cy)) + ry + 1;
        int n = bot - top + 1;
        if (static_cast<int>(wy.size()) < n) wy.resize(n);
        float wsum = 0.0f;
        for (int j = 0; j < n; ++j) {
            wy[j] = cubic_keys_weight((cy - float(top + j)) / fy);
            wsum += wy[j];
        }
        if (wsum != 0.0f) {
            for (int j = 0; j < n; ++j) wy[j] /= wsum;
        }
        for (int x = 0; x < dst_w; ++x) {
            float r0 = 0.0f, g0 = 0.0f, b0 = 0.0f;
            for (int j = 0; j < n; ++j) {
                int sy_i = std::min(std::max(top + j, 0), src.h - 1);
                float w = wy[j];
                const float* p = tmp.data() + (static_cast<size_t>(sy_i) * dst_w + x) * 3;
                r0 += w * p[0];
                g0 += w * p[1];
                b0 += w * p[2];
            }
            r0 = std::min(std::max(r0, 0.0f), 255.0f);
            g0 = std::min(std::max(g0, 0.0f), 255.0f);
            b0 = std::min(std::max(b0, 0.0f), 255.0f);
            size_t idx = static_cast<size_t>(y) * dst_w + x;
            out_chw[0 * hw + idx] = r0 * (1.0f / 127.5f) - 1.0f;
            out_chw[1 * hw + idx] = g0 * (1.0f / 127.5f) - 1.0f;
            out_chw[2 * hw + idx] = b0 * (1.0f / 127.5f) - 1.0f;
        }
    }
}

// Pack resized CHW frames into Qwen4 spatial-merge BF16 patches [grid_t * grid_h * grid_w, 1536]
static void pack_qwen4_patches(const std::vector<std::vector<float>>& frames_chw,
                               int dst_h, int dst_w,
                               const std::vector<double>& frame_ts,
                               PreprocessedVisual& out) {
    constexpr int P = 16;
    constexpr int M = 2;
    constexpr int TP = 2;
    const size_t nf_raw = frames_chw.size();
    const size_t nf_pad = (nf_raw % TP == 0) ? nf_raw : (nf_raw + 1);
    const uint32_t gt = static_cast<uint32_t>(nf_pad / TP);
    const uint32_t gh = static_cast<uint32_t>(dst_h / P);
    const uint32_t gw = static_cast<uint32_t>(dst_w / P);
    const uint32_t bh = gh / M;
    const uint32_t bw = gw / M;

    out.grid_t = gt;
    out.grid_h = gh;
    out.grid_w = gw;
    out.pixel_values_bf16.resize(static_cast<size_t>(gt) * gh * gw * 1536ULL);
    out.pair_timestamps_s.resize(gt);
    for (uint32_t ft = 0; ft < gt; ++ft) {
        size_t i0 = std::min(static_cast<size_t>(ft * 2), nf_raw - 1);
        size_t i1 = std::min(static_cast<size_t>(ft * 2 + 1), nf_raw - 1);
        double t0 = (i0 < frame_ts.size()) ? frame_ts[i0] : double(i0) * 0.5;
        double t1 = (i1 < frame_ts.size()) ? frame_ts[i1] : double(i1) * 0.5;
        out.pair_timestamps_s[ft] = 0.5 * (t0 + t1);
    }

    const size_t hw = static_cast<size_t>(dst_h) * dst_w;
    size_t patch_idx = 0;
    for (uint32_t ft = 0; ft < gt; ++ft) {
        const auto& f0 = frames_chw[std::min(static_cast<size_t>(ft * 2), nf_raw - 1)];
        const auto& f1 = frames_chw[std::min(static_cast<size_t>(ft * 2 + 1), nf_raw - 1)];
        for (uint32_t br = 0; br < bh; ++br) {
            for (uint32_t bc = 0; bc < bw; ++bc) {
                for (uint32_t ir = 0; ir < M; ++ir) {
                    const uint32_t py0 = (br * M + ir) * P;
                    for (uint32_t ic = 0; ic < M; ++ic) {
                        const uint32_t px0 = (bc * M + ic) * P;
                        uint16_t* dst = out.pixel_values_bf16.data() + patch_idx * 1536ULL;
                        size_t k = 0;
                        // Channel-major (C=3, T=2, pH=16, pW=16)
                        for (int c = 0; c < 3; ++c) {
                            const float* ch0 = f0.data() + static_cast<size_t>(c) * hw;
                            const float* ch1 = f1.data() + static_cast<size_t>(c) * hw;
                            for (int dy = 0; dy < P; ++dy) {
                                const float* r0 = ch0 + static_cast<size_t>(py0 + dy) * dst_w + px0;
                                for (int dx = 0; dx < P; ++dx) dst[k++] = float_to_bf16_rne(r0[dx]);
                            }
                            for (int dy = 0; dy < P; ++dy) {
                                const float* r1 = ch1 + static_cast<size_t>(py0 + dy) * dst_w + px0;
                                for (int dx = 0; dx < P; ++dx) dst[k++] = float_to_bf16_rne(r1[dx]);
                            }
                        }
                        ++patch_idx;
                    }
                }
            }
        }
    }
}

static bool preprocess_image_src(const std::string& src, PreprocessedVisual& out, std::string& err) {
    std::vector<uint8_t> raw;
    if (!load_media_bytes(src, raw, err)) return false;
    RgbFrame fr;
    if (!decode_image_bytes_rgb(raw.data(), raw.size(), fr, err)) return false;
    int dst_h = 0, dst_w = 0;
    // Matches RadixArk/Qwen4-35B-A3B-NVFP4 preprocessor_config.json (65536..16777216, cap to 2048x2048 for sanity)
    smart_resize(fr.h, fr.w, 32, 65536LL, 4194304LL, dst_h, dst_w);
    std::vector<std::vector<float>> chws(1);
    resize_bicubic_norm_chw(fr, dst_h, dst_w, chws[0]);
    pack_qwen4_patches(chws, dst_h, dst_w, {0.0}, out);
    out.content_hash = fnv1a64(raw.data(), raw.size());
    return true;
}

static bool preprocess_video_src(const std::string& src, const std::vector<std::string>& frame_srcs,
                                 float fps, PreprocessedVisual& out, std::string& err) {
    std::vector<RgbFrame> frames;
    uint64_t h = 14695981039346656037ULL;
    if (!frame_srcs.empty()) {
        float eff_fps = (fps > 0.05f && fps <= 60.0f) ? fps : 2.0f;
        frames.reserve(frame_srcs.size());
        for (size_t i = 0; i < frame_srcs.size(); ++i) {
            std::vector<uint8_t> raw;
            if (!load_media_bytes(frame_srcs[i], raw, err)) return false;
            h ^= fnv1a64(raw.data(), raw.size()) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
            RgbFrame fr;
            if (!decode_image_bytes_rgb(raw.data(), raw.size(), fr, err)) return false;
            fr.timestamp_s = double(i) / double(eff_fps);
            frames.push_back(std::move(fr));
        }
    } else {
        std::vector<uint8_t> raw;
        if (!load_media_bytes(src, raw, err)) return false;
        h = fnv1a64(raw.data(), raw.size());
        if (!decode_video_bytes_rgb(raw.data(), raw.size(), fps, frames, err)) return false;
    }
    if (frames.empty()) { err = "video contained 0 frames"; return false; }

    // Cap per-frame pixels cleanly so multi-frame videos stay fast & within max_pixels
    const int64_t nf_eff = std::max<int64_t>(2, static_cast<int64_t>((frames.size() + 1) & ~size_t(1)));
    const int64_t max_per_frame = std::min<int64_t>(491520LL, 16777216LL / (nf_eff / 2));
    int dst_h = 0, dst_w = 0;
    smart_resize(frames[0].h, frames[0].w, 32, 4096LL, max_per_frame, dst_h, dst_w);

    std::vector<std::vector<float>> chws(frames.size());
    std::vector<double> ts(frames.size());
    for (size_t i = 0; i < frames.size(); ++i) {
        resize_bicubic_norm_chw(frames[i], dst_h, dst_w, chws[i]);
        ts[i] = frames[i].timestamp_s;
    }
    pack_qwen4_patches(chws, dst_h, dst_w, ts, out);
    out.content_hash = h | 1ULL;
    return true;
}

}  // namespace q4_media
