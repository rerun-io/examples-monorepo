#pragma once
#include "source.hpp"
#include <HTP/QnnHtpDevice.h>

inline QnnHtpPerfInfrastructure_PowerConfig_t powerConfig(const std::string &name, uint32_t id) {
    QnnHtpPerfInfrastructure_PowerConfig_t cfg{};
    cfg.option = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_DCVS_V3;
    auto &d = cfg.dcvsV3Config;
    d.contextId = id;
    d.setDcvsEnable = d.setBusParams = d.setCoreParams = 1;
    d.powerMode = QNN_HTP_PERF_INFRASTRUCTURE_POWERMODE_PERFORMANCE_MODE;
    auto corner = DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER;
    if (name == "high") {
        corner = DCVS_VOLTAGE_VCORNER_TURBO;
    } else if (name == "balanced") {
        d.dcvsEnable = 1;
        d.powerMode = QNN_HTP_PERF_INFRASTRUCTURE_POWERMODE_ADJUST_UP_DOWN;
        corner = DCVS_VOLTAGE_VCORNER_NOM;
    } else if (name == "power_saver") {
        d.dcvsEnable = 1;
        d.powerMode = QNN_HTP_PERF_INFRASTRUCTURE_POWERMODE_POWER_SAVER_MODE;
        corner = DCVS_VOLTAGE_VCORNER_SVS;
    } else {
        require(name == "burst", "invalid --perf-profile");
    }
    d.setSleepLatency = !d.dcvsEnable;
    d.sleepLatency = 40;
    d.busVoltageCornerMin = d.coreVoltageCornerMin =
        d.dcvsEnable ? DCVS_VOLTAGE_VCORNER_MIN_VOLTAGE_CORNER : corner;
    d.busVoltageCornerTarget = d.coreVoltageCornerTarget = corner;
    d.busVoltageCornerMax = d.coreVoltageCornerMax = corner;
    return cfg;
}
