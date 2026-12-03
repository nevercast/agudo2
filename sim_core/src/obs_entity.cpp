#include "obs_entity.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace agudo {

namespace {

constexpr float kInvSideWallX = 1.f / 4096.f;
constexpr float kInvBackWallY = 1.f / 5120.f;
constexpr float kInvCeilingZ = 1.f / 2044.f;
constexpr float kInvCarMaxSpeed = 1.f / 2300.f;
constexpr float kInvBallMaxSpeed = 1.f / 6000.f;
constexpr float kInvCarMaxAngVel = 1.f / 5.5f;
constexpr float kInvBallMaxAngVel = 1.f / 6.0f;
constexpr float kInvFieldDiag = 1.f / 10240.f;
constexpr float kBackWallY = 5120.f;
constexpr float kGoalCenterZ = 642.775f * 0.5f;

struct Vec3f {
    float x, y, z;
};

inline Vec3f canon_vec(const RocketSim::Vec& v, bool flip_xy) {
    return flip_xy ? Vec3f{-v.x, -v.y, v.z} : Vec3f{v.x, v.y, v.z};
}

inline Vec3f canon_pod(const Vec3Pod& v, bool flip_xy) {
    return flip_xy ? Vec3f{-v.x, -v.y, v.z} : Vec3f{v.x, v.y, v.z};
}

inline Vec3f sub(const Vec3f& a, const Vec3f& b) {
    return Vec3f{a.x - b.x, a.y - b.y, a.z - b.z};
}

inline float length(const Vec3f& v) {
    return std::sqrt(v.x * v.x + v.y * v.y + v.z * v.z);
}

inline float dot3(const Vec3f& a, const Vec3f& b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

inline Vec3f to_ego_local(
    const Vec3f& v,
    const Vec3f& ego_fwd,
    const Vec3f& ego_right,
    const Vec3f& ego_up) {
    return Vec3f{dot3(v, ego_fwd), dot3(v, ego_right), dot3(v, ego_up)};
}

inline void write_car_token(
    float* dst,
    const RocketSim::CarState& cs,
    const Vec3f& ego_pos,
    const Vec3f& ego_fwd,
    const Vec3f& ego_right,
    const Vec3f& ego_up,
    bool is_ego,
    bool flip_xy) {
    const Vec3f pos = canon_vec(cs.pos, flip_xy);
    const Vec3f rel = sub(pos, ego_pos);
    const Vec3f vel = canon_vec(cs.vel, flip_xy);
    const Vec3f fwd = canon_vec(cs.rotMat.forward, flip_xy);
    const Vec3f up = canon_vec(cs.rotMat.up, flip_xy);
    const Vec3f ang = canon_vec(cs.angVel, flip_xy);

    dst[0] = pos.x * kInvSideWallX;
    dst[1] = pos.y * kInvBackWallY;
    dst[2] = pos.z * kInvCeilingZ;

    if (is_ego) {
        // Ego car-local velocity (forward, lateral skid, vertical)
        const Vec3f v_loc = to_ego_local(vel, ego_fwd, ego_right, ego_up);
        dst[3] = v_loc.x * kInvCarMaxSpeed;
        dst[4] = v_loc.y * kInvCarMaxSpeed;
        dst[5] = v_loc.z * kInvCarMaxSpeed;
    } else {
        // Other car position in ego cockpit frame (fwd, right, up)
        const Vec3f rel_loc = to_ego_local(rel, ego_fwd, ego_right, ego_up);
        dst[3] = rel_loc.x * kInvSideWallX;
        dst[4] = rel_loc.y * kInvSideWallX;
        dst[5] = rel_loc.z * kInvCeilingZ;
    }

    dst[6] = vel.x * kInvCarMaxSpeed;
    dst[7] = vel.y * kInvCarMaxSpeed;
    dst[8] = vel.z * kInvCarMaxSpeed;

    dst[9] = fwd.x;
    dst[10] = fwd.y;
    dst[11] = fwd.z;

    dst[12] = up.x;
    dst[13] = up.y;
    dst[14] = up.z;

    dst[15] = ang.x * kInvCarMaxAngVel;
    dst[16] = ang.y * kInvCarMaxAngVel;
    dst[17] = ang.z * kInvCarMaxAngVel;

    dst[18] = cs.boost * 0.01f;
    dst[19] = cs.isOnGround ? 1.f : 0.f;
    dst[20] = cs.HasFlipOrJump() ? 1.f : 0.f;
    dst[21] = cs.isDemoed ? 1.f : 0.f;
    dst[22] = cs.demoRespawnTimer / 3.0f;
    dst[23] = cs.isSupersonic ? 1.f : 0.f;
    dst[24] = cs.hasJumped ? 1.f : 0.f;
    dst[25] = cs.isFlipping ? 1.f : 0.f;
}

}  // namespace

void build_entity_obs_for_player(
    int ego_idx,
    int num_players,
    const RocketSim::CarState* car_states,
    const RocketSim::Team* car_teams,
    const RocketSim::BallState& ball_state,
    const RocketSim::BoostPadState* pad_states,
    const BoostPadSymmetry& pad_sym,
    float* out_entities,
    uint8_t* out_mask) {
    std::memset(out_entities, 0, sizeof(float) * ENTITY_COUNT * ENTITY_DIM);
    std::memset(out_mask, 0, sizeof(uint8_t) * ENTITY_COUNT);

    const RocketSim::Team ego_team = car_teams[ego_idx];
    const bool flip_xy = (ego_team == RocketSim::Team::ORANGE);
    const RocketSim::CarState& ego = car_states[ego_idx];
    const Vec3f ego_pos = canon_vec(ego.pos, flip_xy);
    const Vec3f ego_vel = canon_vec(ego.vel, flip_xy);
    const Vec3f ego_fwd = canon_vec(ego.rotMat.forward, flip_xy);
    const Vec3f ego_right = canon_vec(ego.rotMat.right, flip_xy);
    const Vec3f ego_up = canon_vec(ego.rotMat.up, flip_xy);

    // Slot 0: Ego car
    write_car_token(
        out_entities + SLOT_EGO * ENTITY_DIM,
        ego, ego_pos, ego_fwd, ego_right, ego_up, true, flip_xy);
    out_mask[SLOT_EGO] = 1;

    // Slot 1: Ball
    const Vec3f ball_pos = canon_vec(ball_state.pos, flip_xy);
    const Vec3f ball_vel = canon_vec(ball_state.vel, flip_xy);
    const Vec3f ball_ang = canon_vec(ball_state.angVel, flip_xy);
    const Vec3f ball_rel_pos = sub(ball_pos, ego_pos);
    const Vec3f ball_rel_vel = sub(ball_vel, ego_vel);
    const Vec3f ball_loc_pos = to_ego_local(ball_rel_pos, ego_fwd, ego_right, ego_up);
    const Vec3f ball_loc_vel = to_ego_local(ball_rel_vel, ego_fwd, ego_right, ego_up);
    const float ball_dist = length(ball_rel_pos);
    const float inv_ball_dist = 1.f / (ball_dist + 1e-3f);
    const Vec3f opp_goal{0.f, kBackWallY, kGoalCenterZ};
    const Vec3f own_goal{0.f, -kBackWallY, kGoalCenterZ};
    const Vec3f ball_to_opp = sub(opp_goal, ball_pos);

    {
        float* dst = out_entities + SLOT_BALL * ENTITY_DIM;
        dst[0] = ball_pos.x * kInvSideWallX;
        dst[1] = ball_pos.y * kInvBackWallY;
        dst[2] = ball_pos.z * kInvCeilingZ;

        // Ego cockpit-local ball offset (forward, right/steer+1, up)
        dst[3] = ball_loc_pos.x * kInvSideWallX;
        dst[4] = ball_loc_pos.y * kInvSideWallX;
        dst[5] = ball_loc_pos.z * kInvCeilingZ;

        dst[6] = ball_vel.x * kInvCarMaxSpeed;
        dst[7] = ball_vel.y * kInvCarMaxSpeed;
        dst[8] = ball_vel.z * kInvCarMaxSpeed;

        // Ego cockpit-local relative ball velocity
        dst[9] = ball_loc_vel.x * kInvCarMaxSpeed;
        dst[10] = ball_loc_vel.y * kInvCarMaxSpeed;
        dst[11] = ball_loc_vel.z * kInvCarMaxSpeed;

        dst[12] = ball_ang.x * kInvBallMaxAngVel;
        dst[13] = ball_ang.y * kInvBallMaxAngVel;
        dst[14] = ball_ang.z * kInvBallMaxAngVel;

        dst[15] = ball_to_opp.x * kInvSideWallX;
        dst[16] = ball_to_opp.y * kInvBackWallY;
        dst[17] = ball_to_opp.z * kInvCeilingZ;

        // Direct unit direction to ball in ego cockpit frame: (fwd_dot, right_dot, up_dot) in [-1, 1]
        dst[18] = ball_loc_pos.x * inv_ball_dist;
        dst[19] = ball_loc_pos.y * inv_ball_dist;
        dst[20] = ball_loc_pos.z * inv_ball_dist;

        dst[21] = length(ball_vel) * kInvBallMaxSpeed;
        dst[22] = ball_dist * kInvFieldDiag;
        dst[23] = 1.f;
        out_mask[SLOT_BALL] = 1;
    }

    // Slots 2..3 (Teammates) and 4..6 (Opponents)
    int tm_count = 0;
    int opp_count = 0;
    for (int i = 0; i < num_players; ++i) {
        if (i == ego_idx) continue;
        if (car_teams[i] == ego_team) {
            if (tm_count < MAX_TEAMMATES) {
                const int slot = SLOT_TEAMMATES_START + tm_count;
                write_car_token(
                    out_entities + slot * ENTITY_DIM,
                    car_states[i], ego_pos, ego_fwd, ego_right, ego_up, false, flip_xy);
                out_mask[slot] = 1;
                ++tm_count;
            }
        } else {
            if (opp_count < MAX_OPPONENTS) {
                const int slot = SLOT_OPPONENTS_START + opp_count;
                write_car_token(
                    out_entities + slot * ENTITY_DIM,
                    car_states[i], ego_pos, ego_fwd, ego_right, ego_up, false, flip_xy);
                out_mask[slot] = 1;
                ++opp_count;
            }
        }
    }

    // Slot 7: Global / Ego mechanics context token
    {
        float* dst = out_entities + SLOT_CONTEXT * ENTITY_DIM;
        const Vec3f ego_to_opp_loc = to_ego_local(sub(opp_goal, ego_pos), ego_fwd, ego_right, ego_up);
        const Vec3f ego_to_own_loc = to_ego_local(sub(own_goal, ego_pos), ego_fwd, ego_right, ego_up);

        dst[0] = ego_to_opp_loc.x * kInvBackWallY;
        dst[1] = ego_to_opp_loc.y * kInvBackWallY;
        dst[2] = ego_to_opp_loc.z * kInvCeilingZ;

        dst[3] = ego_to_own_loc.x * kInvBackWallY;
        dst[4] = ego_to_own_loc.y * kInvBackWallY;
        dst[5] = ego_to_own_loc.z * kInvCeilingZ;

        dst[6] = static_cast<float>(tm_count) * 0.5f;
        dst[7] = static_cast<float>(opp_count) / 3.0f;
        dst[8] = ego.hasJumped ? 1.f : 0.f;
        dst[9] = ego.hasDoubleJumped ? 1.f : 0.f;
        dst[10] = ego.hasFlipped ? 1.f : 0.f;
        dst[11] = ego.isJumping ? 1.f : 0.f;
        dst[12] = ego.isFlipping ? 1.f : 0.f;
        dst[13] = ego.isAutoFlipping ? 1.f : 0.f;
        dst[14] = ego.jumpTime / 0.2f;
        dst[15] = ego.flipTime / 0.65f;
        dst[16] = ego.airTimeSinceJump / 1.5f;
        dst[17] = ego.handbrakeVal;
        dst[18] = ego.lastControls.throttle;
        dst[19] = ego.lastControls.steer;
        dst[20] = ego.lastControls.pitch;
        dst[21] = ego.lastControls.yaw;
        dst[22] = ego.lastControls.roll;
        dst[23] = ego.lastControls.boost ? 1.f : 0.f;
        dst[24] = ego.lastControls.jump ? 1.f : 0.f;
        dst[25] = ego.lastControls.handbrake ? 1.f : 0.f;
        out_mask[SLOT_CONTEXT] = 1;
    }

    // Slots 8..41: 34 Boost pads (canonical order relative to ego's attacking direction)
    for (int k = 0; k < NUM_BOOST_PADS; ++k) {
        const int phys_idx = flip_xy ? pad_sym.swap_teams[k] : k;
        const Vec3f pad_pos = canon_pod(pad_sym.positions[phys_idx], flip_xy);
        const Vec3f pad_rel = sub(pad_pos, ego_pos);
        const Vec3f pad_to_ball = sub(ball_pos, pad_pos);
        const RocketSim::BoostPadState& ps = pad_states[phys_idx];

        const int slot = SLOT_PADS_START + k;
        float* dst = out_entities + slot * ENTITY_DIM;
        dst[0] = pad_pos.x * kInvSideWallX;
        dst[1] = pad_pos.y * kInvBackWallY;
        dst[2] = pad_pos.z * kInvCeilingZ;

        const Vec3f pad_loc = to_ego_local(pad_rel, ego_fwd, ego_right, ego_up);
        dst[3] = pad_loc.x * kInvSideWallX;
        dst[4] = pad_loc.y * kInvSideWallX;
        dst[5] = pad_loc.z * kInvCeilingZ;

        dst[6] = pad_sym.is_big[phys_idx] ? 1.f : 0.f;
        dst[7] = ps.isActive ? 1.f : 0.f;
        dst[8] = ps.cooldown * 0.1f;
        dst[9] = length(pad_rel) * kInvFieldDiag;
        dst[10] = length(pad_to_ball) * kInvFieldDiag;
        // dst[11..23] remain 0.f
        out_mask[slot] = 1;
    }
}

void build_entity_obs_from_snapshot(
    const ArenaSnapshot& snap,
    int ego_idx,
    const BoostPadSymmetry& pad_sym,
    float* out_entities,
    uint8_t* out_mask) {
    const int n_players = static_cast<int>(snap.num_blue) + snap.num_orange;
    RocketSim::CarState cars[MAX_CARS]{};
    RocketSim::Team teams[MAX_CARS]{};
    for (int i = 0; i < n_players; ++i) {
        const auto& src = snap.cars[i];
        teams[i] = src.team == 0 ? RocketSim::Team::BLUE : RocketSim::Team::ORANGE;
        cars[i].pos = RocketSim::Vec(src.pos.x, src.pos.y, src.pos.z);
        cars[i].vel = RocketSim::Vec(src.vel.x, src.vel.y, src.vel.z);
        cars[i].angVel = RocketSim::Vec(src.ang_vel.x, src.ang_vel.y, src.ang_vel.z);
        cars[i].rotMat = RocketSim::RotMat(
            RocketSim::Vec(src.rot_mat.forward.x, src.rot_mat.forward.y, src.rot_mat.forward.z),
            RocketSim::Vec(src.rot_mat.right.x, src.rot_mat.right.y, src.rot_mat.right.z),
            RocketSim::Vec(src.rot_mat.up.x, src.rot_mat.up.y, src.rot_mat.up.z));
        cars[i].isOnGround = src.is_on_ground != 0;
        cars[i].hasJumped = src.has_jumped != 0;
        cars[i].hasDoubleJumped = src.has_double_jumped != 0;
        cars[i].hasFlipped = src.has_flipped != 0;
        cars[i].isFlipping = src.is_flipping != 0;
        cars[i].isJumping = src.is_jumping != 0;
        cars[i].isSupersonic = src.is_supersonic != 0;
        cars[i].isAutoFlipping = src.is_auto_flipping != 0;
        cars[i].isDemoed = src.is_demoed != 0;
        cars[i].jumpTime = src.jump_time;
        cars[i].flipTime = src.flip_time;
        cars[i].airTime = src.air_time;
        cars[i].airTimeSinceJump = src.air_time_since_jump;
        cars[i].boost = src.boost;
        cars[i].handbrakeVal = src.handbrake_val;
        cars[i].demoRespawnTimer = src.demo_respawn_timer;
        cars[i].lastControls.throttle = src.last_controls.throttle;
        cars[i].lastControls.steer = src.last_controls.steer;
        cars[i].lastControls.pitch = src.last_controls.pitch;
        cars[i].lastControls.yaw = src.last_controls.yaw;
        cars[i].lastControls.roll = src.last_controls.roll;
        cars[i].lastControls.jump = src.last_controls.jump != 0;
        cars[i].lastControls.boost = src.last_controls.boost != 0;
        cars[i].lastControls.handbrake = src.last_controls.handbrake != 0;
    }

    RocketSim::BallState ball{};
    ball.pos = RocketSim::Vec(snap.ball.pos.x, snap.ball.pos.y, snap.ball.pos.z);
    ball.vel = RocketSim::Vec(snap.ball.vel.x, snap.ball.vel.y, snap.ball.vel.z);
    ball.angVel = RocketSim::Vec(snap.ball.ang_vel.x, snap.ball.ang_vel.y, snap.ball.ang_vel.z);

    RocketSim::BoostPadState pads[NUM_BOOST_PADS]{};
    for (int i = 0; i < NUM_BOOST_PADS; ++i) {
        pads[i].isActive = snap.boost_pads[i].is_active != 0;
        pads[i].cooldown = snap.boost_pads[i].cooldown;
    }

    build_entity_obs_for_player(
        ego_idx, n_players, cars, teams, ball, pads, pad_sym, out_entities, out_mask);
}

}  // namespace agudo
