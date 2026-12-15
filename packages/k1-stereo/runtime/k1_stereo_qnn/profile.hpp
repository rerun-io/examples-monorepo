#pragma once
#include "model.hpp"
#include "source.hpp"
#include <algorithm>
#include <sstream>

inline void check(uint64_t error, const char *operation) {
    if (error) {
        throw std::runtime_error(std::string(operation) + " failed, QNN status " + std::to_string(error));
    }
}

struct ProfileHandle {
    const QNN_INTERFACE_VER_TYPE &api;
    Qnn_ProfileHandle_t handle = nullptr;
    ~ProfileHandle() {
        if (handle)
            api.profileFree(handle);
    }
};

struct Profile {
    struct Op {
        std::string identifier;
        double us;
        int stage;
    };
    std::vector<Op> ops;
    QnnProfile_Level_t level = QNN_PROFILE_LEVEL_DETAILED;

    // Each failed attempt releases its handle before the next one. The caller times all attempts.
    template <class Run>
    void execute(const QNN_INTERFACE_VER_TYPE &api, Qnn_BackendHandle_t backend, int stage, Run run) {
        if (!(api.profileCreate && api.profileFree && api.profileGetEvents && api.profileGetSubEvents &&
              api.profileGetEventData)) {
            fprintf(stderr, "warning: QNN profiling API unavailable, continuing without profiling\n");
            level = 0;
        }
        while (level) {
            Qnn_ProfileHandle_t handle = nullptr;
            auto rc = api.profileCreate(backend, level, &handle);
            if (!rc) {
                ProfileHandle capture{api, handle};
                rc = run(handle);
                if (!rc) {
                    // Inference has completed. Never execute twice for a failed event query.
                    auto previous = ops.size();
                    try {
                        const QnnProfile_EventId_t *events = nullptr;
                        uint32_t count = 0;
                        check(api.profileGetEvents(handle, &events, &count), "profileGetEvents");
                        collect(api, events, count, stage);
                    } catch (const std::runtime_error &error) {
                        ops.resize(previous);
                        level = 0;
                        fprintf(stderr, "warning: stage %d profiling disabled: %s\n", stage, error.what());
                    }
                    return;
                }
                auto code = QNN_GET_ERROR_CODE(rc);
                if (code != QNN_GRAPH_ERROR_SET_PROFILE && code != QNN_GRAPH_ERROR_PROFILE_IN_USE &&
                    code != QNN_GRAPH_ERROR_UNSUPPORTED_FEATURE)
                    check(rc, "graphExecute");
            }
            bool detailed = level == QNN_PROFILE_LEVEL_DETAILED;
            fprintf(stderr, "warning: stage %d QNN %s profiling rejected (status %u), retrying %s\n", stage,
                    detailed ? "DETAILED" : "BASIC", unsigned(QNN_GET_ERROR_CODE(rc)),
                    detailed ? "with BASIC" : "without profiling");
            level = detailed ? QNN_PROFILE_LEVEL_BASIC : 0;
        }
        check(run(nullptr), "graphExecute");
    }

    void collect(const QNN_INTERFACE_VER_TYPE &api, const QnnProfile_EventId_t *events, uint32_t count,
                 int stage) {
        for (uint32_t i = 0; i < count; ++i) {
            QnnProfile_EventData_t data = QNN_PROFILE_EVENT_DATA_INIT;
            auto rc = api.profileGetEventData(events[i], &data);
            // HTP reports separate cycles and microseconds trees. Never treat cycles as time.
            if (rc == QNN_PROFILE_ERROR_INCOMPATIBLE_EVENT && api.profileGetExtendedEventData) {
                QnnProfile_ExtendedEventData_t ext = QNN_PROFILE_EXTENDED_EVENT_DATA_INIT;
                check(api.profileGetExtendedEventData(events[i], &ext), "profileGetExtendedEventData");
                require(ext.version == QNN_PROFILE_DATA_VERSION_1, "unsupported profile data version");
                auto &v = ext.v1;
                if (v.type == QNN_PROFILE_EVENTTYPE_NODE && v.unit == QNN_PROFILE_EVENTUNIT_MICROSEC) {
                    double us;
                    switch (v.value.dataType) {
                    case QNN_DATATYPE_UINT_64:
                        us = v.value.uint64Value;
                        break;
                    case QNN_DATATYPE_UINT_32:
                        us = v.value.uint32Value;
                        break;
                    case QNN_DATATYPE_FLOAT_32:
                        us = v.value.floatValue;
                        break;
                    case QNN_DATATYPE_FLOAT_64:
                        us = v.value.doubleValue;
                        break;
                    default:
                        throw std::runtime_error("unsupported node time encoding");
                    }
                    require(std::isfinite(us) && us >= 0, "invalid node time");
                    ops.push_back({v.identifier ? v.identifier : "", us, stage});
                }
            } else {
                check(rc, "profileGetEventData");
                if (data.type == QNN_PROFILE_EVENTTYPE_NODE && data.unit == QNN_PROFILE_EVENTUNIT_MICROSEC)
                    ops.push_back({data.identifier ? data.identifier : "", double(data.value), stage});
            }
            const QnnProfile_EventId_t *children = nullptr;
            uint32_t n = 0;
            check(api.profileGetSubEvents(events[i], &children, &n), "profileGetSubEvents");
            if (n)
                collect(api, children, n, stage);
        }
    }
    std::string json() {
        std::stable_sort(ops.begin(), ops.end(), [](const Op &a, const Op &b) { return a.us > b.us; });
        std::ostringstream out;
        out << R"({"frame":0,"level":")"
            << (level == QNN_PROFILE_LEVEL_DETAILED ? "detailed"
                : level == QNN_PROFILE_LEVEL_BASIC  ? "basic"
                                                    : "disabled")
            << R"(","ops":[)";
        for (size_t i = 0; i < ops.size() && i < 30; ++i) {
            auto &op = ops[i];
            if (i)
                out << ',';
            out << R"({"identifier":")";
            for (unsigned char c : op.identifier) {
                if (c < 32) {
                    char escaped[7];
                    snprintf(escaped, sizeof escaped, "\\u%04x", c);
                    out << escaped;
                } else {
                    if (c == '"' || c == '\\')
                        out << '\\';
                    out << c;
                }
            }
            out << R"(","type":)" << QNN_PROFILE_EVENTTYPE_NODE << R"(,"unit":)"
                << QNN_PROFILE_EVENTUNIT_MICROSEC << R"(,"value_us":)" << op.us << R"(,"stage":)" << op.stage
                << "}";
        }
        return out.str() + "]}\n";
    }
};
