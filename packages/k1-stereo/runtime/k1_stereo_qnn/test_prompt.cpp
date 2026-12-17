// CPU reference graph: upsample(prompt) * mean(rgb, channels).
#include "model.hpp"
#include <QnnOpDef.h>

extern "C" int QnnModel_composeGraphs(Qnn_BackendHandle_t, QNN_INTERFACE_VER_TYPE api,
                                      Qnn_ContextHandle_t context, const void **, uint32_t,
                                      GraphInfo ***result, uint32_t *count, bool, QnnLog_Callback_t,
                                      QnnLog_Level_t) {
    static uint32_t rgb[] = {1, 448, 544, 3}, prompt[] = {1, 192, 256, 1}, depth[] = {1, 448, 544, 1};
    static Qnn_Tensor_t t[6];
    static GraphInfo info{nullptr, "prompt_test", t, 2, t + 2, 1};
    static GraphInfo *graph = &info;
    if (api.graphCreate(context, info.name, nullptr, &info.graph))
        return 1;
    const char *names[] = {"rgb", "prompt", "depth", "up", "gray", "axis"};
    static uint32_t one = 1, axis = 3;
    for (int i = 0; i < 6; ++i) {
        t[i] = QNN_TENSOR_INIT;
        auto &v = t[i].v1;
        v.name = names[i];
        v.memType = QNN_TENSORMEMTYPE_RAW;
        v.type = i < 2    ? QNN_TENSOR_TYPE_APP_WRITE
                 : i == 2 ? QNN_TENSOR_TYPE_APP_READ
                          : QNN_TENSOR_TYPE_NATIVE;
        v.rank = 4;
        v.dimensions = i == 0 ? rgb : i == 1 ? prompt : depth;
        v.dataType = QNN_DATATYPE_FLOAT_32;
        if (i == 5) {
            v.type = QNN_TENSOR_TYPE_STATIC;
            v.rank = 1;
            v.dimensions = &one;
            v.dataType = QNN_DATATYPE_UINT_32;
            v.clientBuf = {&axis, sizeof(axis)};
        }
        if (auto rc = api.tensorCreateGraphTensor(info.graph, &t[i]))
            return rc;
    }
    Qnn_OpConfig_t op = QNN_OPCONFIG_INIT;
    auto &v = op.v1;
    v.packageName = QNN_OP_PACKAGE_NAME_QTI_AISW;
    v.name = "expand";
    v.typeName = QNN_OP_RESIZE_NEAREST_NEIGHBOR;
    v.numOfInputs = v.numOfOutputs = 1;
    v.inputTensors = t + 1;
    v.outputTensors = t + 3;
    if (api.graphAddNode(info.graph, op))
        return 3;
    Qnn_Param_t params[] = {QNN_PARAM_INIT, QNN_PARAM_INIT};
    params[0].paramType = QNN_PARAMTYPE_TENSOR;
    params[0].name = QNN_OP_REDUCE_MEAN_PARAM_AXES;
    params[0].tensorParam = t[5];
    params[1].paramType = QNN_PARAMTYPE_SCALAR;
    params[1].name = QNN_OP_REDUCE_MEAN_PARAM_KEEP_DIMS;
    params[1].scalarParam.dataType = QNN_DATATYPE_BOOL_8;
    params[1].scalarParam.bool8Value = 1;
    v.name = "luma";
    v.typeName = QNN_OP_REDUCE_MEAN;
    v.numOfParams = 2;
    v.params = params;
    v.inputTensors = t;
    v.outputTensors = t + 4;
    if (api.graphAddNode(info.graph, op))
        return 4;
    v.name = "product";
    v.typeName = QNN_OP_ELEMENT_WISE_MULTIPLY;
    v.numOfParams = 0;
    v.params = nullptr;
    v.numOfInputs = 2;
    v.inputTensors = t + 3;
    v.outputTensors = t + 2;
    if (api.graphAddNode(info.graph, op))
        return 5;
    *result = &graph;
    *count = 1;
    return 0;
}
extern "C" int QnnModel_freeGraphsInfo(GraphInfo ***result, uint32_t) {
    *result = nullptr;
    return 0;
}
