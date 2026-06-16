#include "TrajectoryIO.h"

json MakeTrajectoryJson(
    int traj_id,
    const std::vector<std::vector<float>>& traj_vec)
{
    json obj;
    obj["target_id"] = traj_id;
    obj["self_traj"] = traj_vec;

    // ===== 核心：自己作为自己的邻居 =====
    // obj["neighbor_count"] = 1;
    obj["neighbor_count"] = 0;
    obj["neighbor_trajs"] = json::array();
    // obj["neighbor_trajs"].push_back(traj_vec);  // 自己当邻居

    return obj;
}
