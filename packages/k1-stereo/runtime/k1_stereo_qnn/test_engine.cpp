#include "engine.hpp"
#include "rrd.hpp"
#include <cassert>
int main(int argc, char **argv) {
    assert(argc == 2 && "usage: test_engine K1_CLIP");
    {
        uint32_t rgb[] = {1, 2, 2, 3}, prompt[] = {1, 192, 256, 1}, output[] = {1, 2, 2, 1};
        Qnn_Tensor_t tensors[] = {QNN_TENSOR_INIT, QNN_TENSOR_INIT, QNN_TENSOR_INIT};
        for (int i = 0; i < 3; ++i) {
            auto &t = tensors[i].v1;
            t.name = i == 0 ? "rgb" : i == 1 ? "prompt" : "normalized";
            t.rank = 4;
            t.dimensions = i == 0 ? rgb : i == 1 ? prompt : output;
            t.dataType = QNN_DATATYPE_UFIXED_POINT_8;
            t.quantizeParams.quantizationEncoding = QNN_QUANTIZATION_ENCODING_SCALE_OFFSET;
            t.quantizeParams.scaleOffsetEncoding = {.01f, -10};
        }
        Engine refiner;
        refiner.bind(tensors, 2, tensors + 2, 1);
        refiner.prepare({2, 2, 1., .1}, true, Norm::Unit, true);
        for (int slot : {0, 1}) {
            refiner.ranges[slot] = {1.f + slot, 5.f + slot};
            uint8_t codes[] = {10, 35, 60, 110};
            memcpy(refiner.slots[slot].output.v1.clientBuf.data, codes, sizeof codes);
        }
        for (int slot : {1, 0}) {
            refiner.postprocess(slot);
            assert(refiner.depth == std::vector<float>({1.f + slot, 2.f + slot, 3.f + slot, 5.f + slot}));
        }
        puts("PASS quantized prompt output including normalized zero and alternating ranges");
        Engine logits;
        logits.bind(tensors, 2, tensors + 2, 1);
        logits.prepare({2, 2, 1., .1}, true, Norm::Unit, false, true);
        logits.ranges[0] = {1.f, 5.f};
        uint8_t codes[] = {0, 10, 110, 210};
        memcpy(logits.slots[0].output.v1.clientBuf.data, codes, sizeof codes);
        logits.postprocess();
        // Quantized codes decode to logits -0.1, 0, 1 and 2.
        float expected[] = {2.90008325f, 3.f, 3.92423431f, 4.52318831f};
        for (int i = 0; i < 4; ++i)
            assert(std::abs(logits.depth[i] - expected[i]) < 1e-6f);
        puts("PASS sigmoid LUT for negative, zero and positive quantized prompt logits");
    }
    RrdSource rrd(argv[1]);
    Pair p(rrd.c.pixels());
    Engine e;
    e.load("cpu", "", "./test_graph.so");
    e.prepare(rrd.c, true);
    for (int i = 0; i < 9; i++) {
        assert(rrd.next(p));
        e.preprocess(p, false);
        e.execute();
        e.postprocess();
        for (int j = 0; j < rrd.c.pixels(); j++) {
            assert(e.depth[j] == std::max(0, p.eye[0][j] - p.eye[1][j]));
        }
    }
    puts("PASS QNN CPU subtraction graph, 9 full-frame comparisons (test graph only)");
    // Inject the v73 rejection at the QNN boundary. Successful attempts still run the real CPU graph.
    static auto execute = e.api.graphExecute;
    static auto create = e.api.profileCreate;
    static auto release = e.api.profileFree;
    static int attempts, rejects, handles;
    static Qnn_ErrorHandle_t failure = QNN_GRAPH_ERROR_SET_PROFILE;
    e.api.profileCreate = [](Qnn_BackendHandle_t backend, QnnProfile_Level_t level, Qnn_ProfileHandle_t *p) {
        assert(!handles);
        assert(level == (attempts == 0 ? QNN_PROFILE_LEVEL_DETAILED : QNN_PROFILE_LEVEL_BASIC));
        auto rc = create(backend, level, p);
        if (!rc)
            ++handles;
        return rc;
    };
    e.api.profileFree = [](Qnn_ProfileHandle_t p) {
        assert(handles == 1);
        --handles;
        return release(p);
    };
    e.api.graphExecute = [](Qnn_GraphHandle_t graph, const Qnn_Tensor_t *in, uint32_t ni, Qnn_Tensor_t *out,
                            uint32_t no, Qnn_ProfileHandle_t profile, Qnn_SignalHandle_t signal) {
        assert(bool(profile) == (attempts < 2));
        ++attempts;
        if (attempts <= rejects)
            return failure;
        return execute(graph, in, ni, out, no, profile, signal);
    };
    for (int rejected : {1, 2}) {
        attempts = 0;
        rejects = rejected;
        Profile profile;
        assert(rrd.next(p));
        e.preprocess(p, false);
        e.execute(0, &profile);
        assert(attempts == rejected + 1 && !handles);
        const char *level = rejected == 1 ? "basic" : "disabled";
        assert(profile.json().find(std::string("\"level\":\"") + level + "\"") != std::string::npos);
        e.postprocess();
        for (int j = 0; j < rrd.c.pixels(); ++j)
            assert(e.depth[j] == std::max(0, p.eye[0][j] - p.eye[1][j]));
    }
    failure = QNN_GRAPH_ERROR_INVALID_TENSOR;
    attempts = 0;
    Profile profile;
    try {
        e.execute(0, &profile);
        assert(false);
    } catch (const std::runtime_error &err) {
        assert(std::string(err.what()).find("graphExecute failed") != std::string::npos);
        assert(attempts == 1 && !handles);
    }
    puts("PASS injected QNN 6006 retries BASIC then unprofiled, CPU map parity, fatal tensor error");
    attempts = rejects = 0;
    e.api.profileGetEvents = [](Qnn_ProfileHandle_t, const QnnProfile_EventId_t **,
                                uint32_t *) -> Qnn_ErrorHandle_t { return QNN_PROFILE_ERROR_UNSUPPORTED; };
    Profile unavailable;
    e.execute(0, &unavailable);
    assert(attempts == 1 && !handles &&
           unavailable.json().find("\"level\":\"disabled\"") != std::string::npos);
    puts("PASS unavailable QNN profile events do not repeat a successful execution");
}
