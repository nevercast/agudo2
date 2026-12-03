#include "rewards.hpp"

#include <algorithm>
#include <cmath>

namespace agudo {

namespace {
constexpr float kBackWallY = 5120.f;
constexpr float kInvCarMaxSpeed = 1.f / 2300.f;
constexpr float kInvBallMaxSpeed = 1.f / 6000.f;

inline RocketSim::Team scoring_team_from_ball(const RocketSim::Vec& ball_pos) {
    // Ball in orange net (y > 0) => BLUE scored; ball in blue net (y < 0) => ORANGE scored.
    return ball_pos.y > 0.f ? RocketSim::Team::BLUE : RocketSim::Team::ORANGE;
}
}  // namespace

float target_distance_potential(
    const RocketSim::Vec& car_pos,
    const RocketSim::Vec& ball_pos,
    float normalization_distance) {
    const float ratio = car_pos.Dist(ball_pos) / normalization_distance;
    return 1.f - std::clamp(ratio, 0.f, 1.f);
}

float ball_progress_potential(
    RocketSim::Team team,
    const RocketSim::Vec& ball_pos) {
    const float blue_progress = std::clamp(
        (ball_pos.y + kBackWallY) / (2.f * kBackWallY), 0.f, 1.f);
    return (team == RocketSim::Team::BLUE) ? blue_progress : (1.f - blue_progress);
}

void ArenaRewardState::reset(
    int num_players,
    const RocketSim::CarState* cars,
    const RocketSim::Team* teams,
    const RocketSim::BallState& ball,
    const RewardConfig& cfg) {
    first_touch_awarded = false;
    prev_ball_vel = ball.vel;
    for (int i = 0; i < num_players; ++i) {
        prev_dist_pot[i] = target_distance_potential(cars[i].pos, ball.pos, cfg.normalization_distance);
        prev_prog_pot[i] = ball_progress_potential(teams[i], ball.pos);
        prev_boost[i] = cars[i].boost;
        prev_demoed[i] = cars[i].isDemoed;
    }
}

void ArenaRewardState::compute(
    int num_players,
    const RocketSim::CarState* cars,
    const RocketSim::Team* teams,
    const bool* touched_step,
    const RocketSim::BallState& ball,
    bool goal_scored,
    int8_t terminal_code,
    const RewardConfig& cfg,
    float* out_rewards_2ch) {
    int first_touch_idx = -1;
    if (!first_touch_awarded) {
        for (int i = 0; i < num_players; ++i) {
            if (touched_step[i]) {
                first_touch_idx = i;
                break;
            }
        }
        if (first_touch_idx >= 0) {
            first_touch_awarded = true;
        }
    }

    const bool absorbing = (terminal_code == TERMINAL_NORMAL);
    const RocketSim::Team scorer = goal_scored ? scoring_team_from_ball(ball.pos) : RocketSim::Team::BLUE;
    const float ball_dv = (ball.vel - prev_ball_vel).Length();

    for (int i = 0; i < num_players; ++i) {
        float r_sparse = 0.f;
        if (goal_scored) {
            r_sparse = (teams[i] == scorer ? 1.f : -1.f) * cfg.goal_weight;
        }

        const float dist_pot = target_distance_potential(cars[i].pos, ball.pos, cfg.normalization_distance);
        const float prog_pot = ball_progress_potential(teams[i], ball.pos);

        const float dist_delta = (absorbing ? 0.f : cfg.potential_gamma * dist_pot) - prev_dist_pot[i];
        const float prog_delta = (absorbing ? 0.f : cfg.potential_gamma * prog_pot) - prev_prog_pot[i];

        prev_dist_pot[i] = dist_pot;
        prev_prog_pot[i] = prog_pot;

        float r_shape =
            cfg.target_distance_weight * dist_delta +
            cfg.ball_progress_weight * prog_delta;
        if (i == first_touch_idx) {
            r_shape += cfg.first_touch_weight;
        }
        if (touched_step[i]) {
            if (cfg.touch_weight != 0.f) {
                r_shape += cfg.touch_weight;
            }
            if (cfg.touch_accel_weight != 0.f) {
                r_shape += cfg.touch_accel_weight * std::clamp(ball_dv / 2000.f, 0.f, 1.5f);
            }
            if (cfg.aerial_touch_weight != 0.f && !cars[i].isOnGround && ball.pos.z > 150.f) {
                r_shape += cfg.aerial_touch_weight * std::clamp((ball.pos.z - 150.f) / 850.f, 0.f, 1.f);
            }
        }
        if (cfg.boost_pickup_weight != 0.f && !absorbing && !cars[i].isDemoed && !prev_demoed[i]) {
            const float d_boost = cars[i].boost - prev_boost[i];
            if (d_boost > 1.f) {
                r_shape += cfg.boost_pickup_weight * std::clamp(d_boost * 0.01f, 0.f, 1.f);
            }
        }
        prev_boost[i] = cars[i].boost;
        prev_demoed[i] = cars[i].isDemoed;
        if (cfg.vel_to_ball_weight != 0.f || cfg.face_ball_weight != 0.f) {
            const RocketSim::Vec to_ball = ball.pos - cars[i].pos;
            const float dist = to_ball.Length();
            if (dist > 1e-3f) {
                const RocketSim::Vec dir = to_ball / dist;
                if (cfg.vel_to_ball_weight != 0.f) {
                    const float v_proj = std::clamp(cars[i].vel.Dot(dir) * kInvCarMaxSpeed, -1.f, 1.f);
                    r_shape += cfg.vel_to_ball_weight * v_proj;
                }
                if (cfg.face_ball_weight != 0.f) {
                    const float f_proj = std::clamp(cars[i].rotMat.forward.Dot(dir), -1.f, 1.f);
                    r_shape += cfg.face_ball_weight * f_proj;
                }
            }
        }
        if (cfg.vel_ball_to_goal_weight != 0.f) {
            const float opp_y = (teams[i] == RocketSim::Team::BLUE) ? kBackWallY : -kBackWallY;
            const RocketSim::Vec to_goal = RocketSim::Vec(0.f, opp_y, 321.f) - ball.pos;
            const float g_dist = to_goal.Length();
            if (g_dist > 1e-3f) {
                const RocketSim::Vec g_dir = to_goal / g_dist;
                const float bv_proj = std::clamp(ball.vel.Dot(g_dir) * kInvBallMaxSpeed, -1.f, 1.f);
                r_shape += cfg.vel_ball_to_goal_weight * bv_proj;
            }
        }

        out_rewards_2ch[i * 2 + 0] = r_sparse;
        out_rewards_2ch[i * 2 + 1] = r_shape;
    }
    prev_ball_vel = ball.vel;
}

}  // namespace agudo
