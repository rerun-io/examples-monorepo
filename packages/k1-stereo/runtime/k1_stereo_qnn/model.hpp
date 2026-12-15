#pragma once
#include <QnnInterface.h>

// Generated QNN model library ABI. The SDK runtime headers only cover the backend.
struct GraphInfo {
    Qnn_GraphHandle_t graph;
    const char *name;
    Qnn_Tensor_t *inputs;
    uint32_t nInputs;
    Qnn_Tensor_t *outputs;
    uint32_t nOutputs;
};
using Compose = int (*)(Qnn_BackendHandle_t, QNN_INTERFACE_VER_TYPE, Qnn_ContextHandle_t, const void **,
                        uint32_t, GraphInfo ***, uint32_t *, bool, QnnLog_Callback_t, QnnLog_Level_t);
using Release = int (*)(GraphInfo ***, uint32_t);
