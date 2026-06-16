#pragma once
#include "json.hpp"
#include <vector>

using json = nlohmann::json;

json MakeTrajectoryJson(
    int traj_id,
    const std::vector<std::vector<float>>& traj_vec);
