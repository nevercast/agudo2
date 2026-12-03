#pragma once

#include <cstdint>

#include <RocketSim.h>

#include "snapshot.hpp"

namespace agudo {

enum TerminalCode : int8_t {
    TERMINAL_NOT_TERMINAL = 0,
    TERMINAL_NORMAL = 1,
    TERMINAL_TRUNCATED = 2,
};

struct RewardConfig {
    float goal_weight = 1.0f;             // Channel 0 (r_sparse): goals only
    float first_touch_weight = 0.25f;     // Channel 1 (r_shape): first touch bonus (annealed -> 0)
    float touch_weight = 0.0f;            // Channel 1 (r_shape): per-touch bonus (annealed -> 0)
    float target_distance_weight = 0.05f; // Channel 1 (r_shape): boundary-aware PBRS
    float ball_progress_weight = 0.10f;   // Channel 1 (r_shape): boundary-aware PBRS
    float vel_to_ball_weight = 0.0f;      // Channel 1 (r_shape): car velocity toward ball (annealed -> 0)
    float vel_ball_to_goal_weight = 0.0f; // Channel 1 (r_shape): ball velocity toward opp goal (annealed -> 0)
    float face_ball_weight = 0.0f;        // Channel 1 (r_shape): car nose alignment to ball (annealed -> 0)
    float touch_accel_weight = 0.0f;      // Channel 1 (r_shape): |dv_ball|/2000 on touch (power-shots/flips)
    float aerial_touch_weight = 0.0f;     // Channel 1 (r_shape): clamp((ball_z-150)/850, 0, 1) on touch
    float boost_pickup_weight = 0.0f;     // Channel 1 (r_shape): positive boost pickup delta / 100
    float normalization_distance = 12000.0f;
    float potential_gamma = 0.99f;
};

float target_distance_potential(
    const RocketSim::Vec& car_pos,
    const RocketSim::Vec& ball_pos,
    float normalization_distance);

float ball_progress_potential(
    RocketSim::Team team,
    const RocketSim::Vec& ball_pos);

// Per-arena 2-channel boundary-aware PBRS state (zero heap allocation).
// Channel 0: r_sparse (goals only: +goal_weight / -goal_weight)
// Channel 1: r_shape  (first_touch + boundary-aware PBRS: NORMAL zeroes successor potential;
//                      TRUNCATED / NOT_TERMINAL preserves gamma * Phi(s') - Phi(s)).
struct ArenaRewardState {
    float prev_dist_pot[MAX_CARS]{};
    float prev_prog_pot[MAX_CARS]{};
    float prev_boost[MAX_CARS]{};
    bool prev_demoed[MAX_CARS]{};
    RocketSim::Vec prev_ball_vel{};
    bool first_touch_awarded = false;

    void reset(
        int num_players,
        const RocketSim::CarState* cars,
        const RocketSim::Team* teams,
        const RocketSim::BallState& ball,
        const RewardConfig& cfg);

    // out_rewards_2ch: [num_players * 2], row-major [p, 0]=r_sparse, [p, 1]=r_shape
    void compute(
        int num_players,
        const RocketSim::CarState* cars,
        const RocketSim::Team* teams,
        const bool* touched_step,
        const RocketSim::BallState& ball,
        bool goal_scored,
        int8_t terminal_code,
        const RewardConfig& cfg,
        float* out_rewards_2ch);
};

}  // namespace agudo
