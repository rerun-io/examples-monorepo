// Integration fixture only. Execute a real QNN CPU subtraction, not a stereo estimator.
#include "model.hpp"
#include <QnnOpDef.h>

extern "C" int QnnModel_composeGraphs(Qnn_BackendHandle_t, QNN_INTERFACE_VER_TYPE api,
                                      Qnn_ContextHandle_t context, const void **, uint32_t,
                                      GraphInfo ***result, uint32_t *count, bool, QnnLog_Callback_t,
                                      QnnLog_Level_t) {
#ifdef COARSE
    static uint32_t dims[] = {1, 256, 320, 1};
#else
    static uint32_t dims[] = {1, 448, 544, 1};
#endif
    static Qnn_Tensor_t tensors[3] = {QNN_TENSOR_INIT, QNN_TENSOR_INIT, QNN_TENSOR_INIT};
    static GraphInfo info{nullptr, "subtract", tensors, 2, tensors + 2, 1};
    static GraphInfo *graph = &info;
    if (api.graphCreate(context, info.name, nullptr, &info.graph)) {
        return 1;
    }
    const char *names[] = {"left", "right", "difference"};
    for (int i = 0; i < 3; i++) {
        auto &t = tensors[i].v1;
        t.name = names[i];
        t.memType = QNN_TENSORMEMTYPE_RAW;
        t.type = i == 2 ? QNN_TENSOR_TYPE_APP_READ : QNN_TENSOR_TYPE_APP_WRITE;
        t.dataType = QNN_DATATYPE_FLOAT_32;
        t.rank = 4;
        t.dimensions = dims;
        if (auto rc = api.tensorCreateGraphTensor(info.graph, &tensors[i])) {
            return rc;
        }
    }
    Qnn_OpConfig_t op = QNN_OPCONFIG_INIT;
    op.v1.name = info.name;
    op.v1.packageName = QNN_OP_PACKAGE_NAME_QTI_AISW;
    op.v1.typeName = QNN_OP_ELEMENT_WISE_SUBTRACT;
    op.v1.numOfInputs = 2;
    op.v1.inputTensors = tensors;
    op.v1.numOfOutputs = 1;
    op.v1.outputTensors = tensors + 2;
    if (api.graphAddNode(info.graph, op)) {
        return 3;
    }
    *result = &graph;
    *count = 1;
    return 0;
}
extern "C" int QnnModel_freeGraphsInfo(GraphInfo ***result, uint32_t) {
    *result = nullptr;
    return 0;
}
