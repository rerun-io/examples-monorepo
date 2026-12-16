#pragma once
#include "rrd.hpp"

#include <cstring>
#include <fstream>
#include <string>
#include <vector>

// Minimal uncompressed RRF2 (.rrd) writer used ONLY by host tests (test.cpp, test_chain.cpp).
// Produces valid RRF2 ArrowMsg frames with standard Arrow IPC Schema + RecordBatch payloads.
namespace rrd_test {

// Backward-growing FlatBuffers builder (standard FlatBuffers layout, 4-byte aligned).
struct FbBuilder {
    Bytes buf;
    size_t pos = 0;

    explicit FbBuilder(size_t cap = 4096) : buf(cap, 0), pos(cap) {}
    size_t offset() const { return buf.size() - pos; }
    void align(size_t a) {
        while ((buf.size() - pos) % a) {
            --pos;
            buf[pos] = 0;
        }
    }
    template <class T> void put(T v) {
        align(sizeof(T));
        pos -= sizeof(T);
        std::memcpy(buf.data() + pos, &v, sizeof(T));
    }
    uint32_t write_string(const std::string &s) {
        align(4);
        size_t pad = (4 - ((s.size() + 1) % 4)) % 4;
        pos -= pad;
        std::memset(buf.data() + pos, 0, pad);
        pos -= 1;
        buf[pos] = 0;
        pos -= s.size();
        std::memcpy(buf.data() + pos, s.data(), s.size());
        put<uint32_t>(uint32_t(s.size()));
        return uint32_t(offset());
    }
    uint32_t write_offset_vec(const std::vector<uint32_t> &offs) {
        align(4);
        for (size_t i = offs.size(); i-- > 0;) {
            put<uint32_t>(uint32_t(offset() + 4 - offs[i]));
        }
        put<uint32_t>(uint32_t(offs.size()));
        return uint32_t(offset());
    }
    // Build a table with fields written in reverse slot order via (slot, kind, value):
    // kind: 0=absent, 1=u8, 2=i16, 4=u32/ref(target offset), 8=i64.
    struct FieldVal {
        int slot;
        int kind;  // 1=u8, 2=i16, 4=ref, 8=i64
        int64_t val;
    };
    uint32_t write_table(int maxSlots, const std::vector<FieldVal> &fields) {
        align(4);
        std::vector<uint16_t> slotOff(size_t(maxSlots), 0);
        size_t tableEnd = offset();
        // Write 8-byte, then 4-byte, then 2-byte, then 1-byte fields for natural alignment.
        for (int pass : {8, 4, 2, 1}) {
            for (const auto &f : fields) {
                if (f.kind != pass) {
                    continue;
                }
                if (pass == 8) {
                    put<int64_t>(f.val);
                } else if (pass == 4) {
                    align(4);
                    uint32_t cur = uint32_t(offset() + 4);
                    put<uint32_t>(cur - uint32_t(f.val));
                } else if (pass == 2) {
                    put<int16_t>(int16_t(f.val));
                } else {
                    put<uint8_t>(uint8_t(f.val));
                }
                slotOff[size_t(f.slot)] = uint16_t(offset());
            }
        }
        align(4);
        put<int32_t>(0);  // placeholder for vtable soffset
        size_t tableStart = offset();
        uint16_t tableSize = uint16_t(tableStart - tableEnd);
        for (uint16_t &o : slotOff) {
            if (o) {
                o = uint16_t(tableStart - o);
            }
        }
        // Write vtable right before table.
        for (size_t i = slotOff.size(); i-- > 0;) {
            put<uint16_t>(slotOff[i]);
        }
        put<uint16_t>(tableSize);
        put<uint16_t>(uint16_t(4 + slotOff.size() * 2));
        size_t vtStart = offset();
        int32_t rel = int32_t(vtStart - tableStart);
        std::memcpy(buf.data() + (buf.size() - tableStart), &rel, 4);
        return uint32_t(tableStart);
    }
    Bytes finish(uint32_t rootOff) {
        align(4);
        uint32_t cur = uint32_t(offset() + 4);
        put<uint32_t>(cur - rootOff);
        size_t len = buf.size() - pos;
        size_t padded = (len + 7) & ~size_t(7);
        Bytes out(padded, 0);
        std::memcpy(out.data(), buf.data() + pos, len);
        return out;
    }
};

struct FieldSpec {
    std::string name;
    uint8_t typeId;
    std::vector<FieldSpec> children;
};

inline uint32_t build_field(FbBuilder &fb, const FieldSpec &fs) {
    std::vector<uint32_t> childOffs;
    for (const auto &c : fs.children) {
        childOffs.push_back(build_field(fb, c));
    }
    uint32_t childrenVec = childOffs.empty() ? 0 : fb.write_offset_vec(childOffs);
    uint32_t nameOff = fb.write_string(fs.name);
    std::vector<FbBuilder::FieldVal> vals = {{0, 4, nameOff}, {1, 1, 1}, {2, 1, fs.typeId}};
    if (childrenVec) {
        vals.push_back({5, 4, childrenVec});
    }
    return fb.write_table(7, vals);
}

inline Bytes build_schema_ipc(const std::string &entityPath, const std::vector<FieldSpec> &fields) {
    FbBuilder fb(8192);
    uint32_t kOff = fb.write_string("rerun:entity_path");
    uint32_t vOff = fb.write_string(entityPath);
    uint32_t kvOff = fb.write_table(2, {{0, 4, kOff}, {1, 4, vOff}});
    uint32_t metaVec = fb.write_offset_vec({kvOff});
    std::vector<uint32_t> fOffs;
    for (const auto &f : fields) {
        fOffs.push_back(build_field(fb, f));
    }
    uint32_t fVec = fb.write_offset_vec(fOffs);
    uint32_t schemaOff = fb.write_table(4, {{0, 2, 0}, {1, 4, fVec}, {2, 4, metaVec}});
    uint32_t msgOff = fb.write_table(5, {{0, 2, 4}, {1, 1, 1}, {2, 4, schemaOff}, {3, 8, 0}});
    Bytes meta = fb.finish(msgOff);
    Bytes out(8 + meta.size(), 0);
    uint32_t cont = 0xffffffffu, mlen = uint32_t(meta.size());
    std::memcpy(out.data(), &cont, 4);
    std::memcpy(out.data() + 4, &mlen, 4);
    std::memcpy(out.data() + 8, meta.data(), meta.size());
    return out;
}

inline Bytes build_batch_ipc(int64_t numRows, const std::vector<Bytes> &bufs) {
    Bytes body;
    std::vector<std::pair<int64_t, int64_t>> spans;
    for (const auto &b : bufs) {
        size_t off = (body.size() + 7) & ~size_t(7);
        body.resize(off, 0);
        spans.push_back({int64_t(off), int64_t(b.size())});
        body.insert(body.end(), b.begin(), b.end());
    }
    body.resize((body.size() + 7) & ~size_t(7), 0);

    FbBuilder fb(8192);
    fb.align(8);
    for (size_t i = spans.size(); i-- > 0;) {
        fb.put<int64_t>(spans[i].second);
        fb.put<int64_t>(spans[i].first);
    }
    fb.put<uint32_t>(uint32_t(spans.size()));
    uint32_t bufVec = uint32_t(fb.offset());
    uint32_t batchOff = fb.write_table(4, {{0, 8, numRows}, {2, 4, bufVec}});
    uint32_t msgOff = fb.write_table(5, {{0, 2, 4}, {1, 1, 3}, {2, 4, batchOff}, {3, 8, int64_t(body.size())}});
    Bytes meta = fb.finish(msgOff);

    Bytes out(8 + meta.size() + body.size() + 8, 0);
    uint32_t cont = 0xffffffffu, mlen = uint32_t(meta.size());
    std::memcpy(out.data(), &cont, 4);
    std::memcpy(out.data() + 4, &mlen, 4);
    std::memcpy(out.data() + 8, meta.data(), meta.size());
    if (!body.empty()) {
        std::memcpy(out.data() + 8 + meta.size(), body.data(), body.size());
    }
    std::memcpy(out.data() + 8 + meta.size() + body.size(), &cont, 4);  // EOS (len = 0)
    return out;
}

inline void append_varint(Bytes &out, uint64_t v) {
    do {
        uint8_t b = uint8_t(v & 0x7f);
        v >>= 7;
        if (v) {
            b |= 0x80;
        }
        out.push_back(b);
    } while (v);
}

struct Writer {
    std::ofstream file;

    explicit Writer(const std::string &path) : file(path, std::ios::binary) {
        const uint8_t hdr[12] = {'R', 'R', 'F', '2', 0, 46, 1, 0, 0, 2, 0, 0};
        file.write(reinterpret_cast<const char *>(hdr), sizeof hdr);
        require(bool(file), "cannot create test .rrd");
    }

    void write_chunk(const std::string &entity, bool isStatic, const std::vector<FieldSpec> &fields,
                     int64_t numRows, const std::vector<Bytes> &bufs) {
        Bytes ipc = build_schema_ipc(entity, fields);
        Bytes batch = build_batch_ipc(numRows, bufs);
        ipc.insert(ipc.end(), batch.begin(), batch.end());
        Bytes pb;
        append_varint(pb, (2u << 3) | 0u);  // compression = 1 (None)
        append_varint(pb, 1);
        append_varint(pb, (3u << 3) | 0u);  // uncompressed_size
        append_varint(pb, ipc.size());
        append_varint(pb, (4u << 3) | 0u);  // encoding = 1 (ArrowIpc)
        append_varint(pb, 1);
        append_varint(pb, (5u << 3) | 2u);  // payload
        append_varint(pb, ipc.size());
        pb.insert(pb.end(), ipc.begin(), ipc.end());
        append_varint(pb, (7u << 3) | 0u);  // is_static
        append_varint(pb, isStatic ? 1 : 0);
        uint64_t msgHdr[2] = {2, pb.size()};
        file.write(reinterpret_cast<const char *>(msgHdr), sizeof msgHdr);
        file.write(reinterpret_cast<const char *>(pb.data()), std::streamsize(pb.size()));
        require(bool(file), "write test .rrd chunk failed");
    }

    static Bytes f32_bytes(const std::vector<float> &v) {
        Bytes b(v.size() * sizeof(float));
        std::memcpy(b.data(), v.data(), b.size());
        return b;
    }
    static Bytes i32_bytes(const std::vector<int32_t> &v) {
        Bytes b(v.size() * sizeof(int32_t));
        std::memcpy(b.data(), v.data(), b.size());
        return b;
    }
    static Bytes i64_bytes(const std::vector<int64_t> &v) {
        Bytes b(v.size() * sizeof(int64_t));
        std::memcpy(b.data(), v.data(), b.size());
        return b;
    }

    void write_calib(Calib c) {
        auto fsl = [](const std::string &name) {
            return FieldSpec{name, 12, {{"item", 16, {{"item", 3, {}}}}}};
        };
        float fy = float(c.fy > 0 ? c.fy : c.fx);
        write_chunk(
            RrdSource::kCam0Pinhole, true,
            {fsl("Pinhole:image_from_camera"), fsl("Pinhole:resolution")}, 1,
            {{}, i32_bytes({0, 1}), {}, {},
             f32_bytes({float(c.fx), 0, 0, 0, fy, 0, float(c.cx), float(c.cy), 1}),
             {}, i32_bytes({0, 1}), {}, {}, f32_bytes({float(c.w), float(c.h)})});
        write_chunk(RrdSource::kCam0Node, true, {fsl("Transform3D:translation")}, 1,
                    {{}, i32_bytes({0, 1}), {}, {}, f32_bytes({0.06f, 0.035f, 0.094f})});
        write_chunk(RrdSource::kCam1Node, true, {fsl("Transform3D:translation")}, 1,
                    {{}, i32_bytes({0, 1}), {}, {},
                     f32_bytes({0.06f, float(0.035 - c.baseline), 0.094f})});
    }

    void write_luma(const std::string &entity, int64_t tNs, const Bytes &luma) {
        FieldSpec timeF{"robot_time", 10, {}};
        FieldSpec imgF{"Image:buffer", 12, {{"item", 12, {{"item", 2, {}}}}}};
        write_chunk(entity, false, {timeF, imgF}, 1,
                    {{}, i64_bytes({tNs}), {}, i32_bytes({0, 1}), {},
                     i32_bytes({0, int32_t(luma.size())}), {}, luma});
    }

    void finish() {
        uint64_t endHdr[2] = {0, 0};
        file.write(reinterpret_cast<const char *>(endHdr), sizeof endHdr);
        file.flush();
        require(bool(file), "finish test .rrd failed");
    }
};

}  // namespace rrd_test
