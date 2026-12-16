#pragma once
#include "source.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <map>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

// Self-contained Rerun 0.46.1 RRF2 (.rrd) reader for offline stereo depth replay.
// Reads static camera calibration (/world/rig_00/cam_00/pinhole + cam_0{0,1} Transform3D)
// and streams rectified stereo luma pairs (/world/rig_00/cam_0{0,1}/pinhole/luma) without
// external library dependencies (keeps the aarch64 binary standalone at GLIBC <= 2.34).
namespace rrd {

inline void lz4_decompress_block(const uint8_t *src, size_t srcLen, Bytes &dst, size_t dstLen) {
    dst.resize(dstLen);
    size_t si = 0, di = 0;
    while (si < srcLen) {
        uint8_t token = src[si++];
        size_t litLen = token >> 4;
        if (litLen == 15) {
            uint8_t b = 255;
            while (b == 255) {
                require(si < srcLen, "truncated LZ4 literal length");
                b = src[si++];
                litLen += b;
            }
        }
        require(si + litLen <= srcLen && di + litLen <= dstLen, "LZ4 literal out of bounds");
        if (litLen) {
            std::memcpy(dst.data() + di, src + si, litLen);
            si += litLen;
            di += litLen;
        }
        if (si == srcLen) {
            break;
        }
        require(si + 2 <= srcLen, "truncated LZ4 offset");
        size_t off = uint16_t(src[si]) | (uint16_t(src[si + 1]) << 8);
        si += 2;
        require(off > 0 && off <= di, "invalid LZ4 match offset");
        size_t matchLen = token & 0x0f;
        if (matchLen == 15) {
            uint8_t b = 255;
            while (b == 255) {
                require(si < srcLen, "truncated LZ4 match length");
                b = src[si++];
                matchLen += b;
            }
        }
        matchLen += 4;
        require(di + matchLen <= dstLen, "LZ4 match out of bounds");
        for (size_t k = 0; k < matchLen; ++k) {
            dst[di] = dst[di - off];
            ++di;
        }
    }
    require(di == dstLen, "LZ4 decompressed size mismatch");
}

struct ArrowMsg {
    uint64_t compression = 0;  // 0=Unspecified, 1=None, 2=LZ4
    uint64_t uncompressedSize = 0;
    const uint8_t *payload = nullptr;
    size_t payloadLen = 0;
    bool hasIsStatic = false;
    bool isStatic = false;
};

inline uint64_t read_varint(const uint8_t *p, size_t n, size_t &i) {
    uint64_t v = 0;
    int shift = 0;
    while (true) {
        require(i < n && shift < 64, "truncated protobuf varint");
        uint8_t b = p[i++];
        v |= uint64_t(b & 0x7f) << shift;
        if (!(b & 0x80)) {
            return v;
        }
        shift += 7;
    }
}

inline ArrowMsg parse_arrow_msg(const uint8_t *p, size_t n) {
    ArrowMsg m;
    size_t i = 0;
    while (i < n) {
        uint64_t tag = read_varint(p, n, i);
        uint64_t fn = tag >> 3, wt = tag & 7;
        if (wt == 0) {
            uint64_t v = read_varint(p, n, i);
            if (fn == 2) {
                m.compression = v;
            } else if (fn == 3) {
                m.uncompressedSize = v;
            } else if (fn == 7) {
                m.hasIsStatic = true;
                m.isStatic = v != 0;
            }
        } else if (wt == 2) {
            uint64_t len = read_varint(p, n, i);
            require(len <= n - i, "truncated protobuf bytes");
            if (fn == 5) {
                m.payload = p + i;
                m.payloadLen = size_t(len);
            }
            i += size_t(len);
        } else if (wt == 1) {
            require(8 <= n - i, "truncated protobuf fixed64");
            i += 8;
        } else if (wt == 5) {
            require(4 <= n - i, "truncated protobuf fixed32");
            i += 4;
        } else {
            throw std::runtime_error("unsupported protobuf wire type in ArrowMsg");
        }
    }
    return m;
}

// Minimal read-only FlatBuffers cursor for Arrow IPC Schema / RecordBatch messages.
struct FbBuf {
    const uint8_t *base;
    size_t len;

    template <class T> T read(size_t off) const {
        require(off <= len && sizeof(T) <= len - off, "FlatBuffers out of bounds");
        T v;
        std::memcpy(&v, base + off, sizeof v);
        return v;
    }
    size_t field_pos(size_t table, int slot) const {
        int32_t vrel = read<int32_t>(table);
        require(vrel <= int64_t(table), "invalid FlatBuffers vtable offset");
        size_t vt = size_t(int64_t(table) - vrel);
        uint16_t vlen = read<uint16_t>(vt);
        size_t entry = 4 + size_t(slot) * 2;
        if (entry + 2 > vlen) {
            return 0;
        }
        uint16_t off = read<uint16_t>(vt + entry);
        return off ? table + off : 0;
    }
    size_t deref(size_t pos) const {
        uint32_t rel = read<uint32_t>(pos);
        require(pos + rel < len, "FlatBuffers ref out of bounds");
        return pos + rel;
    }
    std::string_view str(size_t pos) const {
        size_t s = deref(pos);
        uint32_t n = read<uint32_t>(s);
        require(s + 4 + n <= len, "FlatBuffers string out of bounds");
        return std::string_view(reinterpret_cast<const char *>(base + s + 4), n);
    }
    size_t vec_len(size_t vec) const { return read<uint32_t>(vec); }
    size_t vec_table(size_t vec, size_t idx) const { return deref(vec + 4 + idx * 4); }
};

struct ColumnInfo {
    std::string name;
    std::string component;
    uint8_t typeId = 0;
    size_t bufStart = 0;
    size_t bufCount = 0;
};

inline size_t count_field_buffers(const FbBuf &fb, size_t fieldTable) {
    size_t typePos = fb.field_pos(fieldTable, 2);
    uint8_t typeId = typePos ? fb.read<uint8_t>(typePos) : 0;
    size_t own = 0;
    switch (typeId) {
    case 1:  // Null
        own = 0;
        break;
    case 2:   // Int
    case 3:   // FloatingPoint
    case 6:   // Bool
    case 7:   // Decimal
    case 8:   // Date
    case 9:   // Time
    case 10:  // Timestamp
    case 11:  // Interval
    case 15:  // FixedSizeBinary
    case 18:  // Duration
        own = 2;
        break;
    case 4:   // Binary
    case 5:   // Utf8
    case 19:  // LargeBinary
    case 20:  // LargeUtf8
        own = 3;
        break;
    case 12:  // List
    case 17:  // Map
    case 21:  // LargeList
        own = 2;
        break;
    case 13:  // Struct_
    case 16:  // FixedSizeList
        own = 1;
        break;
    case 14:  // Union
        own = 2;
        break;
    case 22:  // RunEndEncoded
        own = 0;
        break;
    default:
        throw std::runtime_error("unsupported Arrow field type in .rrd");
    }
    size_t childrenPos = fb.field_pos(fieldTable, 5);
    if (childrenPos) {
        size_t vec = fb.deref(childrenPos);
        size_t n = fb.vec_len(vec);
        for (size_t i = 0; i < n; ++i) {
            own += count_field_buffers(fb, fb.vec_table(vec, i));
        }
    }
    return own;
}

inline std::string find_meta(const FbBuf &fb, size_t table, int slot, std::string_view key) {
    size_t mp = fb.field_pos(table, slot);
    if (!mp) {
        return {};
    }
    size_t vec = fb.deref(mp);
    size_t n = fb.vec_len(vec);
    for (size_t i = 0; i < n; ++i) {
        size_t kv = fb.vec_table(vec, i);
        size_t kp = fb.field_pos(kv, 0);
        size_t vp = fb.field_pos(kv, 1);
        if (kp && vp && fb.str(kp) == key) {
            return std::string(fb.str(vp));
        }
    }
    return {};
}

struct ArrowChunk {
    std::string entityPath;
    std::vector<ColumnInfo> cols;
    int64_t numRows = 0;
    struct BufSpan {
        int64_t offset;
        int64_t length;
    };
    std::vector<BufSpan> buffers;
    const uint8_t *body = nullptr;
    size_t bodyLen = 0;

    const ColumnInfo *find(std::string_view key) const {
        for (const auto &c : cols) {
            if (c.component == key || c.name == key) {
                return &c;
            }
        }
        return nullptr;
    }
    const uint8_t *buf_ptr(size_t idx, size_t &outLen) const {
        require(idx < buffers.size(), "Arrow buffer index out of bounds");
        auto b = buffers[idx];
        require(b.offset >= 0 && b.length >= 0 && size_t(b.offset) + size_t(b.length) <= bodyLen,
                "Arrow buffer span out of bounds");
        outLen = size_t(b.length);
        return body + b.offset;
    }
};

inline bool parse_arrow_ipc(const uint8_t *data, size_t len, ArrowChunk &out) {
    out = ArrowChunk{};
    size_t pos = 0;
    bool gotSchema = false, gotBatch = false;
    while (pos + 8 <= len) {
        uint32_t cont = field<uint32_t>(data, int(pos));
        if (cont == 0) {
            break;
        }
        require(cont == 0xffffffffu, "expected Arrow IPC continuation token");
        uint32_t metaLen = field<uint32_t>(data, int(pos + 4));
        pos += 8;
        if (metaLen == 0) {
            break;  // EOS
        }
        require(metaLen <= len - pos, "truncated Arrow IPC metadata");
        FbBuf fb{data + pos, metaLen};
        pos += metaLen;
        size_t root = fb.read<uint32_t>(0);
        size_t htPos = fb.field_pos(root, 1);
        size_t hdrPos = fb.field_pos(root, 2);
        size_t blPos = fb.field_pos(root, 3);
        uint8_t headerType = htPos ? fb.read<uint8_t>(htPos) : 0;
        int64_t bodyLen = blPos ? fb.read<int64_t>(blPos) : 0;
        require(bodyLen >= 0 && size_t(bodyLen) <= len - pos, "truncated Arrow IPC body");
        if (headerType == 1 && hdrPos) {  // Schema
            size_t schema = fb.deref(hdrPos);
            out.entityPath = find_meta(fb, schema, 2, "rerun:entity_path");
            size_t fp = fb.field_pos(schema, 1);
            size_t bufCursor = 0;
            if (fp) {
                size_t vec = fb.deref(fp);
                size_t nf = fb.vec_len(vec);
                out.cols.reserve(nf);
                for (size_t i = 0; i < nf; ++i) {
                    size_t f = fb.vec_table(vec, i);
                    ColumnInfo ci;
                    if (size_t np = fb.field_pos(f, 0)) {
                        ci.name = std::string(fb.str(np));
                    }
                    ci.component = find_meta(fb, f, 6, "rerun:component");
                    if (size_t tp = fb.field_pos(f, 2)) {
                        ci.typeId = fb.read<uint8_t>(tp);
                    }
                    ci.bufStart = bufCursor;
                    ci.bufCount = count_field_buffers(fb, f);
                    bufCursor += ci.bufCount;
                    out.cols.push_back(std::move(ci));
                }
            }
            gotSchema = true;
        } else if (headerType == 3 && hdrPos) {  // RecordBatch
            size_t batch = fb.deref(hdrPos);
            require(!fb.field_pos(batch, 3), "Arrow IPC body compression is not supported");
            size_t lp = fb.field_pos(batch, 0);
            out.numRows = lp ? fb.read<int64_t>(lp) : 0;
            size_t bp = fb.field_pos(batch, 2);
            if (bp) {
                size_t vec = fb.deref(bp);
                size_t nb = fb.vec_len(vec);
                out.buffers.resize(nb);
                for (size_t i = 0; i < nb; ++i) {
                    size_t off = vec + 4 + i * 16;
                    out.buffers[i] = {fb.read<int64_t>(off), fb.read<int64_t>(off + 8)};
                }
            }
            out.body = data + pos;
            out.bodyLen = size_t(bodyLen);
            gotBatch = true;
        }
        pos += size_t(bodyLen);
    }
    return gotSchema && gotBatch;
}

inline bool read_f32_values(const ArrowChunk &ch, std::string_view key, float *dst, size_t count) {
    const auto *col = ch.find(key);
    if (!col || col->bufCount < 2) {
        return false;
    }
    size_t nBytes = 0;
    const uint8_t *ptr = ch.buf_ptr(col->bufStart + col->bufCount - 1, nBytes);
    if (nBytes < count * sizeof(float)) {
        return false;
    }
    std::memcpy(dst, ptr, count * sizeof(float));
    return true;
}

}  // namespace rrd

struct RrdSource {
    static constexpr const char *kCam0Node = "/world/rig_00/cam_00";
    static constexpr const char *kCam1Node = "/world/rig_00/cam_01";
    static constexpr const char *kCam0Pinhole = "/world/rig_00/cam_00/pinhole";
    static constexpr const char *kCam0Luma = "/world/rig_00/cam_00/pinhole/luma";
    static constexpr const char *kCam1Luma = "/world/rig_00/cam_01/pinhole/luma";

    std::ifstream file;
    Calib c{};
    size_t estimatedPairs = 0;
    bool eof = false;
    Bytes rawBuf, ipcBuf;
    std::map<int64_t, Bytes> leftPending, rightPending;
    std::map<int64_t, std::pair<Bytes, Bytes>> ready;

    explicit RrdSource(const char *path) : file(path, std::ios::binary) {
        uint8_t hdr[12];
        require(bool(file.read(reinterpret_cast<char *>(hdr), sizeof hdr)), "cannot open or read .rrd header");
        require(!std::memcmp(hdr, "RRF2", 4), "invalid .rrd magic (expected RRF2)");

        bool hasK = false, hasRes = false, hasT0 = false, hasT1 = false;
        float k[9] = {}, res[2] = {}, t0[3] = {}, t1[3] = {};
        size_t temporalMsgs = 0;
        while (true) {
            uint64_t msgHdr[2];
            if (!file.read(reinterpret_cast<char *>(msgHdr), sizeof msgHdr)) {
                break;
            }
            uint64_t kind = msgHdr[0], len = msgHdr[1];
            if (kind == 0) {
                break;  // End of stream
            }
            if (kind != 2) {
                require(bool(file.seekg(std::streamoff(len), std::ios::cur)), "truncated .rrd message");
                continue;
            }
            rawBuf.resize(size_t(len));
            require(bool(file.read(reinterpret_cast<char *>(rawBuf.data()), std::streamsize(len))),
                    "truncated .rrd ArrowMsg");
            auto msg = rrd::parse_arrow_msg(rawBuf.data(), rawBuf.size());
            if (msg.hasIsStatic && !msg.isStatic) {
                ++temporalMsgs;
                continue;
            }
            rrd::ArrowChunk ch;
            if (!decode_chunk(msg, ch)) {
                continue;
            }
            if (ch.entityPath == kCam0Pinhole) {
                if (rrd::read_f32_values(ch, "Pinhole:image_from_camera", k, 9)) {
                    hasK = true;
                }
                if (rrd::read_f32_values(ch, "Pinhole:resolution", res, 2)) {
                    hasRes = true;
                }
            } else if (ch.entityPath == kCam0Node) {
                if (rrd::read_f32_values(ch, "Transform3D:translation", t0, 3)) {
                    hasT0 = true;
                }
            } else if (ch.entityPath == kCam1Node) {
                if (rrd::read_f32_values(ch, "Transform3D:translation", t1, 3)) {
                    hasT1 = true;
                }
            }
        }
        require(hasK && hasRes, "RRD missing static Pinhole on /world/rig_00/cam_00/pinhole");
        require(hasT0 && hasT1, "RRD missing static Transform3D on /world/rig_00/cam_0{0,1}");
        double dx = double(t1[0]) - double(t0[0]);
        double dy = double(t1[1]) - double(t0[1]);
        double dz = double(t1[2]) - double(t0[2]);
        double baseline = std::sqrt(dx * dx + dy * dy + dz * dz);
        // Column-major Mat3x3: [fx, 0, 0, 0, fy, 0, cx, cy, 1].
        c = {int(std::lround(res[0])), int(std::lround(res[1])), double(k[0]), baseline,
             double(k[4]), double(k[6]), double(k[7])};
        c.pixels();
        estimatedPairs = std::max<size_t>(temporalMsgs / 2, 16);
        rewind();
    }

    void rewind() {
        leftPending.clear();
        rightPending.clear();
        ready.clear();
        eof = false;
        file.clear();
        require(bool(file.seekg(12, std::ios::beg)), "cannot rewind .rrd");
    }

    bool next(Pair &p) {
        const size_t yLen = size_t(c.pixels());
        auto canEmit = [&]() {
            if (ready.empty()) {
                return false;
            }
            if (eof) {
                return true;
            }
            int64_t t = ready.begin()->first;
            bool leftEarlier = !leftPending.empty() && leftPending.begin()->first < t;
            bool rightEarlier = !rightPending.empty() && rightPending.begin()->first < t;
            return !leftEarlier && !rightEarlier;
        };
        while (!canEmit() && !eof) {
            uint64_t msgHdr[2];
            if (!file.read(reinterpret_cast<char *>(msgHdr), sizeof msgHdr)) {
                eof = true;
                break;
            }
            uint64_t kind = msgHdr[0], len = msgHdr[1];
            if (kind == 0) {
                eof = true;
                break;
            }
            if (kind != 2) {
                require(bool(file.seekg(std::streamoff(len), std::ios::cur)), "truncated .rrd message");
                continue;
            }
            rawBuf.resize(size_t(len));
            require(bool(file.read(reinterpret_cast<char *>(rawBuf.data()), std::streamsize(len))),
                    "truncated .rrd ArrowMsg");
            auto msg = rrd::parse_arrow_msg(rawBuf.data(), rawBuf.size());
            if (msg.hasIsStatic && msg.isStatic) {
                continue;
            }
            rrd::ArrowChunk ch;
            if (!decode_chunk(msg, ch)) {
                continue;
            }
            bool isLeft = ch.entityPath == kCam0Luma;
            if (!isLeft && ch.entityPath != kCam1Luma) {
                continue;
            }
            const auto *timeCol = ch.find("robot_time");
            const auto *imgCol = ch.find("Image:buffer");
            if (!timeCol || !imgCol || ch.numRows <= 0) {
                continue;
            }
            size_t tBytes = 0;
            const uint8_t *tPtr = ch.buf_ptr(timeCol->bufStart + 1, tBytes);
            require(tBytes >= size_t(ch.numRows) * sizeof(int64_t), "short robot_time buffer");
            require(imgCol->bufCount == 6, "expected Image:buffer List<List<UInt8>>");
            size_t oBytes = 0, iBytes = 0, dBytes = 0;
            const uint8_t *outerOffPtr = ch.buf_ptr(imgCol->bufStart + 1, oBytes);
            const uint8_t *innerOffPtr = ch.buf_ptr(imgCol->bufStart + 3, iBytes);
            const uint8_t *dataPtr = ch.buf_ptr(imgCol->bufStart + 5, dBytes);
            require(oBytes >= size_t(ch.numRows + 1) * sizeof(int32_t), "short outer offsets");
            for (int64_t r = 0; r < ch.numRows; ++r) {
                int64_t tNs = field<int64_t>(tPtr, int(r * 8));
                int32_t o0 = field<int32_t>(outerOffPtr, int(r * 4));
                int32_t o1 = field<int32_t>(outerOffPtr, int((r + 1) * 4));
                if (o1 <= o0) {
                    continue;
                }
                require(o0 >= 0 && size_t(o0 + 2) * sizeof(int32_t) <= iBytes, "inner offset out of bounds");
                int32_t b0 = field<int32_t>(innerOffPtr, int(o0 * 4));
                int32_t b1 = field<int32_t>(innerOffPtr, int((o0 + 1) * 4));
                require(b0 >= 0 && b1 >= b0 && size_t(b1) <= dBytes, "image slice out of bounds");
                require(size_t(b1 - b0) == yLen, "luma frame byte size mismatch");
                Bytes frame(dataPtr + b0, dataPtr + b1);
                if (isLeft) {
                    auto it = rightPending.find(tNs);
                    if (it != rightPending.end()) {
                        ready.emplace(tNs, std::make_pair(std::move(frame), std::move(it->second)));
                        rightPending.erase(it);
                    } else {
                        leftPending[tNs] = std::move(frame);
                    }
                } else {
                    auto it = leftPending.find(tNs);
                    if (it != leftPending.end()) {
                        ready.emplace(tNs, std::make_pair(std::move(it->second), std::move(frame)));
                        leftPending.erase(it);
                    } else {
                        rightPending[tNs] = std::move(frame);
                    }
                }
            }
        }
        if (ready.empty()) {
            return false;
        }
        auto it = ready.begin();
        p.timestamp = uint64_t(it->first);
        p.eye[0].swap(it->second.first);
        p.eye[1].swap(it->second.second);
        ready.erase(it);
        return true;
    }

private:
    bool decode_chunk(const rrd::ArrowMsg &msg, rrd::ArrowChunk &ch) {
        if (!msg.payload || !msg.payloadLen) {
            return false;
        }
        const uint8_t *ipcPtr = msg.payload;
        size_t ipcLen = msg.payloadLen;
        if (msg.compression == 2) {  // LZ4 block
            rrd::lz4_decompress_block(msg.payload, msg.payloadLen, ipcBuf, size_t(msg.uncompressedSize));
            ipcPtr = ipcBuf.data();
            ipcLen = ipcBuf.size();
        } else {
            require(msg.compression == 0 || msg.compression == 1, "unsupported .rrd compression");
        }
        return rrd::parse_arrow_ipc(ipcPtr, ipcLen, ch);
    }
};
