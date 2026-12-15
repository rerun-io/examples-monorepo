#pragma once
#include "model.hpp"
#include "pixels.hpp"
#include <HTP/QnnHtpDevice.h>
#include <System/QnnSystemInterface.h>
#include <cctype>
#include <dlfcn.h>
#include <optional>
#include <sstream>

inline void check(uint64_t error, const char *operation) {
    if (error) {
        throw std::runtime_error(std::string(operation) + " failed, QNN status " + std::to_string(error));
    }
}
struct Library {
    void *handle = nullptr;
    void open(const char *path) {
        handle = dlopen(path, RTLD_NOW | RTLD_LOCAL);
        if (!handle) {
            throw std::runtime_error(dlerror());
        }
    }
    template <class T> T symbol(const char *name) {
        auto p = dlsym(handle, name);
        if (!p) {
            throw std::runtime_error(dlerror());
        }
        return reinterpret_cast<T>(p);
    }
    ~Library() {
        if (handle) {
            dlclose(handle);
        }
    }
};

struct Tensor {
    Layout shape;
    Codec codec;
    Bytes data[2];
    std::string dimensions, name;
    template <class T>
    explicit Tensor(T &t) : shape(t.dimensions, t.rank), codec{t.dataType}, name(t.name ? t.name : "") {
        if (t.dataType != QNN_DATATYPE_FLOAT_16 && t.dataType != QNN_DATATYPE_FLOAT_32) {
            auto &q = t.quantizeParams;
            require(q.quantizationEncoding == QNN_QUANTIZATION_ENCODING_SCALE_OFFSET,
                    "need per-tensor scale/offset");
            codec.scale = q.scaleOffsetEncoding.scale;
            codec.offset = q.scaleOffsetEncoding.offset;
            require(codec.scale > 0 && std::isfinite(codec.scale), "bad tensor scale");
        }
        std::ostringstream s;
        s << "[";
        for (unsigned i = 0; i < t.rank; i++) {
            s << (i ? "," : "") << t.dimensions[i];
        }
        dimensions = s.str() + "]";
        fprintf(stderr, "%s %s type=0x%x scale=%g offset=%d\n", name.c_str(), dimensions.c_str(), t.dataType,
                codec.scale, codec.offset);
        data[0].resize(shape.w * shape.h * shape.c * codec.bytes());
        t.memType = QNN_TENSORMEMTYPE_RAW;
        t.clientBuf = {data[0].data(), uint32_t(data[0].size())};
    }
};

struct Engine {
    Library backend, system, model;
    QNN_INTERFACE_VER_TYPE api{};
    QNN_SYSTEM_INTERFACE_VER_TYPE sys{};
    Qnn_BackendHandle_t be = nullptr;
    Qnn_DeviceHandle_t dev = nullptr;
    Qnn_ContextHandle_t ctx = nullptr;
    QnnSystemContext_Handle_t metadata = nullptr;
    Qnn_GraphHandle_t graph = nullptr;
    QnnDevice_Infrastructure_t infra = nullptr;
    uint32_t power = 0;
    bool configured = false;
    Bytes binary;
    GraphInfo **graphs = nullptr;
    uint32_t count = 0;
    Release release = nullptr;
    struct Slot {
        Qnn_Tensor_t inputs[2], output;
    };
    Slot slots[2];
    std::optional<Packer> packers[2];
    std::optional<Tensor> tensors[3];
    int left = 0;
    bool outputIsDepth = false;
    std::optional<Resize> resize;
    std::vector<float> depth;
    std::vector<float> lookup;

    ~Engine() {
        if (graphs) {
            release(&graphs, count);
        }
        if (ctx) {
            api.contextFree(ctx, nullptr);
        }
        if (metadata) {
            sys.systemContextFree(metadata);
        }
        if (configured) {
            infra->perfInfra.destroyPowerConfigId(power);
        }
        if (dev) {
            api.deviceFree(dev);
        }
        if (be) {
            api.backendFree(be);
        }
    }
    void boost() {
        require(api.deviceGetInfrastructure, "missing HTP infrastructure");
        check(api.deviceGetInfrastructure(&infra), "deviceGetInfrastructure");
        require(infra && infra->infraType == QNN_HTP_DEVICE_INFRASTRUCTURE_TYPE_PERF,
                "no HTP perf interface");
        auto &perf = infra->perfInfra;
        check(perf.createPowerConfigId(0, 0, &power), "createPowerConfigId");
        configured = true;
        QnnHtpPerfInfrastructure_PowerConfig_t cfg{};
        cfg.option = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_DCVS_V3;
        auto &d = cfg.dcvsV3Config;
        d.contextId = power;
        d.setDcvsEnable = 1;
        d.dcvsEnable = 0;
        // SDK 2.28 expresses burst through PERFORMANCE_MODE with fixed maximum corners.
        d.powerMode = QNN_HTP_PERF_INFRASTRUCTURE_POWERMODE_PERFORMANCE_MODE;
        d.setSleepLatency = 1;
        d.sleepLatency = 40;
        d.setBusParams = d.setCoreParams = 1;
        d.busVoltageCornerMin = d.busVoltageCornerTarget = d.busVoltageCornerMax =
            DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER;
        d.coreVoltageCornerMin = d.coreVoltageCornerTarget = d.coreVoltageCornerMax =
            DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER;
        const QnnHtpPerfInfrastructure_PowerConfig_t *configs[] = {&cfg, nullptr};
        check(perf.setPowerConfig(power, configs), "setPowerConfig");
    }
    void bind(Qnn_Tensor_t *in, unsigned ni, Qnn_Tensor_t *out, unsigned no) {
        require(ni == 2 && no == 1 && in && out, "need two stereo inputs and one output");
        auto &[inputs, output] = slots[0];
        inputs[0] = in[0];
        inputs[1] = in[1];
        output = *out;
        for (int i = 0; i < 3; i++) {
            auto &t = i == 2 ? output : inputs[i];
            if (t.version == QNN_TENSOR_VERSION_1) {
                tensors[i].emplace(t.v1);
            } else if (t.version == QNN_TENSOR_VERSION_2) {
                tensors[i].emplace(t.v2);
            } else {
                throw std::runtime_error("tensor version");
            }
        }
        auto a = tensors[0]->shape, b = tensors[1]->shape, o = tensors[2]->shape;
        require(a.w == b.w && a.h == b.h && o.c == 1, "incompatible stereo shapes");
        depth.resize(o.w * o.h);
        auto names = [](std::string name) {
            for (char &c : name) {
                c = std::tolower(static_cast<unsigned char>(c));
            }
            return name;
        };
        if (names(tensors[0]->name).find("right") != std::string::npos ||
            names(tensors[1]->name).find("left") != std::string::npos) {
            left = 1;
        }
        fprintf(stderr, "left input index %d\n", left);
    }

    template <class G> void retrieve(const G &g) {
        check(api.graphRetrieve(ctx, g.graphName, &graph), "graphRetrieve");
        bind(g.graphInputs, g.numGraphInputs, g.graphOutputs, g.numGraphOutputs);
    }
    template <class B> void fromInfo(const B &b) {
        require(b.numGraphs == 1 && b.graphs, "need a single graph");
        auto &g = b.graphs[0];
        switch (g.version) {
        case QNN_SYSTEM_CONTEXT_GRAPH_INFO_VERSION_1:
            return retrieve(g.graphInfoV1);
        case QNN_SYSTEM_CONTEXT_GRAPH_INFO_VERSION_2:
            return retrieve(g.graphInfoV2);
        case QNN_SYSTEM_CONTEXT_GRAPH_INFO_VERSION_3:
            return retrieve(g.graphInfoV3);
        default:
            throw std::runtime_error("graph info version");
        }
    }
    void loadBinary(const char *path) {
        std::ifstream f(path, std::ios::binary | std::ios::ate);
        require(f.tellg() > 0, "empty or missing context");
        binary.resize(f.tellg());
        f.seekg(0);
        require(bool(f.read((char *)binary.data(), binary.size())), "short context");
        check(sys.systemContextCreate(&metadata), "systemContextCreate");
        const QnnSystemContext_BinaryInfo_t *info = nullptr;
        Qnn_ContextBinarySize_t size = 0;
        check(sys.systemContextGetBinaryInfo(metadata, binary.data(), binary.size(), &info, &size),
              "systemContextGetBinaryInfo");
        check(api.contextCreateFromBinary(be, dev, nullptr, binary.data(), binary.size(), &ctx, nullptr),
              "contextCreateFromBinary");
        switch (info->version) {
        case QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_1:
            return fromInfo(info->contextBinaryInfoV1);
        case QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_2:
            return fromInfo(info->contextBinaryInfoV2);
        case QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_3:
            return fromInfo(info->contextBinaryInfoV3);
        default:
            throw std::runtime_error("binary info version");
        }
    }
    void load(const std::string &kind, const std::string &bin, const std::string &lib) {
        system.open("libQnnSystem.so");
        backend.open(kind == "htp" ? "libQnnHtp.so" : kind == "gpu" ? "libQnnGpu.so" : "libQnnCpu.so");
        const QnnInterface_t **providers = nullptr;
        const QnnSystemInterface_t **systems = nullptr;
        uint32_t n = 0;
        check(
            backend.symbol<decltype(&QnnInterface_getProviders)>("QnnInterface_getProviders")(&providers, &n),
            "getProviders");
        for (unsigned i = 0; i < n; i++) {
            auto v = providers[i]->apiVersion.coreApiVersion;
            if (v.major == QNN_API_VERSION_MAJOR && v.minor >= QNN_API_VERSION_MINOR) {
                api = providers[i]->QNN_INTERFACE_VER_NAME;
                break;
            }
        }
        check(system.symbol<decltype(&QnnSystemInterface_getProviders)>("QnnSystemInterface_getProviders")(
                  &systems, &n),
              "system providers");
        for (unsigned i = 0; i < n; i++) {
            auto v = systems[i]->systemApiVersion;
            if (v.major == QNN_SYSTEM_API_VERSION_MAJOR && v.minor >= QNN_SYSTEM_API_VERSION_MINOR) {
                sys = systems[i]->QNN_SYSTEM_INTERFACE_VER_NAME;
                break;
            }
        }
        require(sys.systemContextCreate && api.backendCreate, "no compatible provider");
        check(api.backendCreate(nullptr, nullptr, &be), "backendCreate");
        if (api.deviceCreate) {
            auto e = api.deviceCreate(nullptr, nullptr, &dev);
            if (kind == "htp" || e != QNN_DEVICE_ERROR_UNSUPPORTED_FEATURE) {
                check(e, "deviceCreate");
            }
        }
        if (kind == "htp") {
            boost();
        }
        if (!bin.empty()) {
            return loadBinary(bin.c_str());
        }
        model.open(lib.c_str());
        auto compose = model.symbol<Compose>("QnnModel_composeGraphs");
        release = model.symbol<Release>("QnnModel_freeGraphsInfo");
        check(api.contextCreate(be, dev, nullptr, &ctx), "contextCreate");
        check(compose(be, api, ctx, nullptr, 0, &graphs, &count, false, nullptr, QNN_LOG_LEVEL_ERROR),
              "composeGraphs");
        require(count == 1 && graphs && *graphs, "need one model graph");
        auto &g = **graphs;
        graph = g.graph;
        check(api.graphFinalize(graph, nullptr, nullptr), "graphFinalize");
        bind(g.inputs, g.nInputs, g.outputs, g.nOutputs);
    }
    void prepare(Calib c, bool isDepth, Norm norm = Norm::Raw, bool pipeline = false) {
        outputIsDepth = isDepth;
        auto l = tensors[0]->shape;
        resize.emplace(c, l.w, l.h);
        for (int i = 0; i < 2; i++) {
            packers[i].emplace(tensors[i]->shape, tensors[i]->codec, *resize, norm);
        }
        if (pipeline) {
            slots[1] = slots[0];
            for (int i = 0; i < 3; i++) {
                auto &t = i == 2 ? slots[1].output : slots[1].inputs[i];
                auto &buf = tensors[i]->data;
                buf[1].resize(buf[0].size());
                auto &client = t.version == QNN_TENSOR_VERSION_1 ? t.v1.clientBuf : t.v2.clientBuf;
                client.data = buf[1].data();
            }
        }
        auto &out = *tensors[2];
        if (out.codec.bytes() <= 2) {
            lookup.resize(1u << (8 * out.codec.bytes()));
            for (uint32_t b = 0; b < lookup.size(); b++) {
                lookup[b] = metric(out.codec.decode(b), c, out.shape.w, isDepth);
            }
        }
    }
    void preprocess(const Pair &p, bool color, int slot = 0) {
        for (int i = 0; i < 2; i++) {
            packers[i]->pack(tensors[i]->data[slot].data(), p.eye[i ^ left].data(), color);
        }
    }
    void execute(int slot = 0) {
        auto &s = slots[slot];
        check(api.graphExecute(graph, s.inputs, 2, &s.output, 1, nullptr, nullptr), "graphExecute");
    }
    // Fuse depth lookup and exact code counts. Each CPU worker owns its histogram.
    template <class T> void unpack(int slot, uint64_t *histogram) {
        auto src = reinterpret_cast<const T *>(tensors[2]->data[slot].data());
        const size_t bins = lookup.size();
#pragma omp parallel
        {
            auto counts = histogram ? histogram + omp_get_thread_num() * bins : nullptr;
#pragma omp for schedule(static)
            for (size_t i = 0; i < depth.size(); i++) {
                auto code = src[i];
                depth[i] = lookup[code];
                if (counts) {
                    ++counts[code];
                }
            }
        }
    }
    void postprocess(int slot = 0, uint64_t *histogram = nullptr) {
        auto &t = *tensors[2];
        if (t.codec.bytes() == 1) {
            return unpack<uint8_t>(slot, histogram);
        }
        if (t.codec.bytes() == 2) {
            return unpack<uint16_t>(slot, histogram);
        }
        auto src = reinterpret_cast<const uint32_t *>(t.data[slot].data());
        for (size_t i = 0; i < depth.size(); i++) {
            depth[i] = metric(t.codec.decode(src[i]), resize->src, t.shape.w, outputIsDepth);
        }
    }
};
