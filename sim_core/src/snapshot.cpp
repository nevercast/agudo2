#include "snapshot.hpp"

#include <cmath>
#include <cstring>
#include <limits>
#include <mutex>
#include <stdexcept>

namespace agudo {

namespace {

inline Vec3Pod to_pod(const RocketSim::Vec& v) { return Vec3Pod{v.x, v.y, v.z}; }
inline RocketSim::Vec from_pod(const Vec3Pod& v) { return RocketSim::Vec(v.x, v.y, v.z); }

inline Mat3Pod to_pod(const RocketSim::RotMat& m) {
    return Mat3Pod{to_pod(m.forward), to_pod(m.right), to_pod(m.up)};
}
inline RocketSim::RotMat from_pod(const Mat3Pod& m) {
    return RocketSim::RotMat(from_pod(m.forward), from_pod(m.right), from_pod(m.up));
}

inline ControlsPod to_pod(const RocketSim::CarControls& c) {
    return ControlsPod{
        c.throttle, c.steer, c.pitch, c.yaw, c.roll,
        static_cast<uint8_t>(c.jump ? 1 : 0),
        static_cast<uint8_t>(c.boost ? 1 : 0),
        static_cast<uint8_t>(c.handbrake ? 1 : 0),
    };
}

inline RocketSim::CarControls from_pod(const ControlsPod& c) {
    RocketSim::CarControls out{};
    out.throttle = c.throttle;
    out.steer = c.steer;
    out.pitch = c.pitch;
    out.yaw = c.yaw;
    out.roll = c.roll;
    out.jump = c.jump != 0;
    out.boost = c.boost != 0;
    out.handbrake = c.handbrake != 0;
    return out;
}

inline Vec3Pod mirror_x_vec(const Vec3Pod& v) { return Vec3Pod{-v.x, v.y, v.z}; }
inline Vec3Pod mirror_x_angvel(const Vec3Pod& w) { return Vec3Pod{w.x, -w.y, -w.z}; }
inline Mat3Pod mirror_x_mat(const Mat3Pod& m) {
    // Reflection S = diag(-1, 1, 1) with right-handedness preserved:
    // forward' = S * forward = (-fx, fy, fz)
    // right'   = -(S * right) = (rx, -ry, -rz)
    // up'      = S * up = (-ux, uy, uz)
    return Mat3Pod{
        Vec3Pod{-m.forward.x, m.forward.y, m.forward.z},
        Vec3Pod{m.right.x, -m.right.y, -m.right.z},
        Vec3Pod{-m.up.x, m.up.y, m.up.z},
    };
}

inline Vec3Pod rot180_vec(const Vec3Pod& v) { return Vec3Pod{-v.x, -v.y, v.z}; }
inline Mat3Pod rot180_mat(const Mat3Pod& m) {
    return Mat3Pod{rot180_vec(m.forward), rot180_vec(m.right), rot180_vec(m.up)};
}

inline ControlsPod mirror_x_controls(const ControlsPod& c) {
    ControlsPod out = c;
    out.steer = -c.steer;
    out.yaw = -c.yaw;
    out.roll = -c.roll;
    return out;
}

int find_nearest_pad(
    const std::array<Vec3Pod, NUM_BOOST_PADS>& positions,
    const std::array<uint8_t, NUM_BOOST_PADS>& is_big,
    float tx, float ty, uint8_t target_big) {
    int best = -1;
    float best_d2 = std::numeric_limits<float>::infinity();
    for (int j = 0; j < NUM_BOOST_PADS; ++j) {
        if (is_big[j] != target_big) continue;
        const float dx = positions[j].x - tx;
        const float dy = positions[j].y - ty;
        const float d2 = dx * dx + dy * dy;
        if (d2 < best_d2) {
            best_d2 = d2;
            best = j;
        }
    }
    if (best < 0 || best_d2 > 25.f) {
        throw std::logic_error("BoostPadSymmetry: failed to match symmetric boost pad");
    }
    return best;
}

}  // namespace

const BoostPadSymmetry& get_default_soccar_pad_symmetry() {
    static std::once_flag init_flag;
    static BoostPadSymmetry sym;
    std::call_once(init_flag, [&]() {
        using namespace RocketSim::RLConst::BoostPads;
        static_assert(LOCS_AMOUNT_BIG + LOCS_AMOUNT_SMALL_SOCCAR == NUM_BOOST_PADS);
        for (int i = 0; i < NUM_BOOST_PADS; ++i) {
            const bool big = i < LOCS_AMOUNT_BIG;
            const RocketSim::Vec p = big ? LOCS_BIG_SOCCAR[i] : LOCS_SMALL_SOCCAR[i - LOCS_AMOUNT_BIG];
            sym.positions[i] = Vec3Pod{p.x, p.y, p.z};
            sym.is_big[i] = big ? 1 : 0;
        }
        for (int i = 0; i < NUM_BOOST_PADS; ++i) {
            const auto& p = sym.positions[i];
            sym.mirror_x[i] = find_nearest_pad(sym.positions, sym.is_big, -p.x, p.y, sym.is_big[i]);
            sym.swap_teams[i] = find_nearest_pad(sym.positions, sym.is_big, -p.x, -p.y, sym.is_big[i]);
        }
    });
    return sym;
}

const BoostPadSymmetry& get_soccar_pad_symmetry(const RocketSim::Arena& arena) {
    (void)arena;
    return get_default_soccar_pad_symmetry();
}

ArenaSnapshot capture_snapshot(
    RocketSim::Arena& arena,
    const std::vector<RocketSim::Car*>& ordered_cars) {
    if (ordered_cars.size() > MAX_CARS) {
        throw std::runtime_error("capture_snapshot: too many cars");
    }

    ArenaSnapshot snap;
    std::memset(&snap, 0, sizeof(snap));
    snap.version = 1;
    snap.tick_count = arena.tickCount;

    const auto bs = arena.ball->GetState();
    snap.ball.pos = to_pod(bs.pos);
    snap.ball.vel = to_pod(bs.vel);
    snap.ball.ang_vel = to_pod(bs.angVel);
    snap.ball.rot_mat = to_pod(bs.rotMat);
    snap.ball.hs_y_target_dir = bs.hsInfo.yTargetDir;
    snap.ball.hs_cur_target_speed = bs.hsInfo.curTargetSpeed;
    snap.ball.hs_time_since_hit = bs.hsInfo.timeSinceHit;

    uint8_t nb = 0, no = 0;
    for (std::size_t i = 0; i < ordered_cars.size(); ++i) {
        RocketSim::Car* car = ordered_cars[i];
        const auto cs = car->GetState();
        CarSnapshot& dst = snap.cars[i];
        dst.team = (car->team == RocketSim::Team::BLUE) ? 0 : 1;
        if (dst.team == 0) ++nb; else ++no;
        dst.active = 1;
        dst.is_on_ground = cs.isOnGround ? 1 : 0;
        dst.has_jumped = cs.hasJumped ? 1 : 0;
        dst.has_double_jumped = cs.hasDoubleJumped ? 1 : 0;
        dst.has_flipped = cs.hasFlipped ? 1 : 0;
        dst.is_flipping = cs.isFlipping ? 1 : 0;
        dst.is_jumping = cs.isJumping ? 1 : 0;
        dst.is_supersonic = cs.isSupersonic ? 1 : 0;
        dst.is_auto_flipping = cs.isAutoFlipping ? 1 : 0;
        dst.is_demoed = cs.isDemoed ? 1 : 0;
        dst.world_has_contact = cs.worldContact.hasContact ? 1 : 0;
        for (int w = 0; w < 4; ++w) {
            dst.wheels_with_contact[w] = cs.wheelsWithContact[w] ? 1 : 0;
        }
        dst.pos = to_pod(cs.pos);
        dst.vel = to_pod(cs.vel);
        dst.ang_vel = to_pod(cs.angVel);
        dst.rot_mat = to_pod(cs.rotMat);
        dst.flip_rel_torque = to_pod(cs.flipRelTorque);
        dst.world_contact_normal = to_pod(cs.worldContact.contactNormal);
        dst.jump_time = cs.jumpTime;
        dst.flip_time = cs.flipTime;
        dst.air_time = cs.airTime;
        dst.air_time_since_jump = cs.airTimeSinceJump;
        dst.boost = cs.boost;
        dst.time_spent_boosting = cs.timeSpentBoosting;
        dst.supersonic_time = cs.supersonicTime;
        dst.handbrake_val = cs.handbrakeVal;
        dst.auto_flip_timer = cs.autoFlipTimer;
        dst.auto_flip_torque_scale = cs.autoFlipTorqueScale;
        dst.demo_respawn_timer = cs.demoRespawnTimer;
        dst.car_contact_other_id = cs.carContact.otherCarID;
        dst.car_contact_cooldown_timer = cs.carContact.cooldownTimer;
        dst.last_controls = to_pod(cs.lastControls);
        dst.controls = to_pod(car->controls);
        dst.vel_impulse_cache = to_pod(car->_velocityImpulseCache);
        if (car->_bulletVehicle.getNumWheels() == 4) {
            for (int w = 0; w < 4; ++w) {
                const auto& wi = car->_bulletVehicle.m_wheelInfo[w];
                dst.wheels[w].steer_angle = wi.m_steerAngle;
                dst.wheels[w].steering = wi.m_steering;
                dst.wheels[w].engine_force = wi.m_engineForce;
                dst.wheels[w].brake = wi.m_brake;
                dst.wheels[w].lat_friction = wi.m_latFriction;
                dst.wheels[w].long_friction = wi.m_longFriction;
                dst.wheels[w].suspension_length = wi.m_raycastInfo.m_suspensionLength;
            }
        }
        dst.ball_hit_valid = cs.ballHitInfo.isValid ? 1 : 0;
        dst.ball_hit_rel_pos = to_pod(cs.ballHitInfo.relativePosOnBall);
        dst.ball_hit_ball_pos = to_pod(cs.ballHitInfo.ballPos);
        dst.ball_hit_extra_vel = to_pod(cs.ballHitInfo.extraHitVel);
        dst.ball_hit_tick = cs.ballHitInfo.tickCountWhenHit;
        dst.ball_hit_extra_impulse_tick = cs.ballHitInfo.tickCountWhenExtraImpulseApplied;
    }
    snap.num_blue = nb;
    snap.num_orange = no;

    const auto& pads = arena.GetBoostPads();
    if (pads.size() != NUM_BOOST_PADS) {
        throw std::runtime_error("capture_snapshot: expected 34 boost pads");
    }
    for (int i = 0; i < NUM_BOOST_PADS; ++i) {
        const auto ps = pads[i]->GetState();
        snap.boost_pads[i].is_active = ps.isActive ? 1 : 0;
        snap.boost_pads[i].cooldown = ps.cooldown;
        snap.boost_pads[i].prev_locked_car_id = ps.prevLockedCarID;
    }

    return snap;
}

void apply_snapshot(
    RocketSim::Arena& arena,
    const std::vector<RocketSim::Car*>& ordered_cars,
    const ArenaSnapshot& snap) {
    const std::size_t expected = static_cast<std::size_t>(snap.num_blue) + snap.num_orange;
    if (ordered_cars.size() != expected) {
        throw std::runtime_error("apply_snapshot: car count mismatch");
    }

    arena.tickCount = snap.tick_count;

    RocketSim::BallState bs{};
    bs.pos = from_pod(snap.ball.pos);
    bs.vel = from_pod(snap.ball.vel);
    bs.angVel = from_pod(snap.ball.ang_vel);
    bs.rotMat = from_pod(snap.ball.rot_mat);
    bs.hsInfo.yTargetDir = snap.ball.hs_y_target_dir;
    bs.hsInfo.curTargetSpeed = snap.ball.hs_cur_target_speed;
    bs.hsInfo.timeSinceHit = snap.ball.hs_time_since_hit;
    arena.ball->SetState(bs);

    for (std::size_t i = 0; i < ordered_cars.size(); ++i) {
        RocketSim::Car* car = ordered_cars[i];
        const CarSnapshot& src = snap.cars[i];
        RocketSim::CarState cs{};
        cs.isOnGround = src.is_on_ground != 0;
        cs.hasJumped = src.has_jumped != 0;
        cs.hasDoubleJumped = src.has_double_jumped != 0;
        cs.hasFlipped = src.has_flipped != 0;
        cs.isFlipping = src.is_flipping != 0;
        cs.isJumping = src.is_jumping != 0;
        cs.isSupersonic = src.is_supersonic != 0;
        cs.isAutoFlipping = src.is_auto_flipping != 0;
        cs.isDemoed = src.is_demoed != 0;
        cs.worldContact.hasContact = src.world_has_contact != 0;
        for (int w = 0; w < 4; ++w) {
            cs.wheelsWithContact[w] = src.wheels_with_contact[w] != 0;
        }
        cs.pos = from_pod(src.pos);
        cs.vel = from_pod(src.vel);
        cs.angVel = from_pod(src.ang_vel);
        cs.rotMat = from_pod(src.rot_mat);
        cs.flipRelTorque = from_pod(src.flip_rel_torque);
        cs.worldContact.contactNormal = from_pod(src.world_contact_normal);
        cs.jumpTime = src.jump_time;
        cs.flipTime = src.flip_time;
        cs.airTime = src.air_time;
        cs.airTimeSinceJump = src.air_time_since_jump;
        cs.boost = src.boost;
        cs.timeSpentBoosting = src.time_spent_boosting;
        cs.supersonicTime = src.supersonic_time;
        cs.handbrakeVal = src.handbrake_val;
        cs.autoFlipTimer = src.auto_flip_timer;
        cs.autoFlipTorqueScale = src.auto_flip_torque_scale;
        cs.demoRespawnTimer = src.demo_respawn_timer;
        cs.carContact.otherCarID = src.car_contact_other_id;
        cs.carContact.cooldownTimer = src.car_contact_cooldown_timer;
        cs.lastControls = from_pod(src.last_controls);
        cs.ballHitInfo.isValid = src.ball_hit_valid != 0;
        cs.ballHitInfo.relativePosOnBall = from_pod(src.ball_hit_rel_pos);
        cs.ballHitInfo.ballPos = from_pod(src.ball_hit_ball_pos);
        cs.ballHitInfo.extraHitVel = from_pod(src.ball_hit_extra_vel);
        cs.ballHitInfo.tickCountWhenHit = src.ball_hit_tick;
        cs.ballHitInfo.tickCountWhenExtraImpulseApplied = src.ball_hit_extra_impulse_tick;

        car->controls = from_pod(src.controls);
        car->SetState(cs);
        car->_velocityImpulseCache = from_pod(src.vel_impulse_cache);
        if (car->_bulletVehicle.getNumWheels() == 4) {
            for (int w = 0; w < 4; ++w) {
                auto& wi = car->_bulletVehicle.m_wheelInfo[w];
                wi.m_steerAngle = src.wheels[w].steer_angle;
                wi.m_steering = src.wheels[w].steering;
                wi.m_engineForce = src.wheels[w].engine_force;
                wi.m_brake = src.wheels[w].brake;
                wi.m_latFriction = src.wheels[w].lat_friction;
                wi.m_longFriction = src.wheels[w].long_friction;
                if (src.wheels[w].suspension_length > 0.f) {
                    wi.m_raycastInfo.m_suspensionLength = src.wheels[w].suspension_length;
                }
            }
        }
    }

    const auto& pads = arena.GetBoostPads();
    for (int i = 0; i < NUM_BOOST_PADS; ++i) {
        RocketSim::BoostPadState ps{};
        ps.isActive = snap.boost_pads[i].is_active != 0;
        ps.cooldown = snap.boost_pads[i].cooldown;
        ps.curLockedCar = nullptr;
        ps.prevLockedCarID = snap.boost_pads[i].prev_locked_car_id;
        pads[i]->SetState(ps);
    }
}

ArenaSnapshot mirror_snapshot_left_right(
    const ArenaSnapshot& snap,
    const BoostPadSymmetry& pad_sym) {
    ArenaSnapshot out = snap;

    out.ball.pos = mirror_x_vec(snap.ball.pos);
    out.ball.vel = mirror_x_vec(snap.ball.vel);
    out.ball.ang_vel = mirror_x_angvel(snap.ball.ang_vel);
    out.ball.rot_mat = mirror_x_mat(snap.ball.rot_mat);

    const int n_cars = static_cast<int>(snap.num_blue) + snap.num_orange;
    for (int i = 0; i < n_cars; ++i) {
        CarSnapshot& c = out.cars[i];
        c.pos = mirror_x_vec(c.pos);
        c.vel = mirror_x_vec(c.vel);
        c.ang_vel = mirror_x_angvel(c.ang_vel);
        c.rot_mat = mirror_x_mat(c.rot_mat);
        c.flip_rel_torque.x = -c.flip_rel_torque.x;
        c.auto_flip_torque_scale = -c.auto_flip_torque_scale;
        c.world_contact_normal = mirror_x_vec(c.world_contact_normal);
        c.last_controls = mirror_x_controls(c.last_controls);
        c.controls = mirror_x_controls(c.controls);
        c.ball_hit_rel_pos = mirror_x_vec(c.ball_hit_rel_pos);
        c.ball_hit_ball_pos = mirror_x_vec(c.ball_hit_ball_pos);
        c.ball_hit_extra_vel = mirror_x_vec(c.ball_hit_extra_vel);
        // Swap left/right wheels: (0,1) front pair, (2,3) rear pair.
        std::swap(c.wheels_with_contact[0], c.wheels_with_contact[1]);
        std::swap(c.wheels_with_contact[2], c.wheels_with_contact[3]);
        std::swap(c.wheels[0], c.wheels[1]);
        std::swap(c.wheels[2], c.wheels[3]);
        for (int w = 0; w < 4; ++w) {
            c.wheels[w].steer_angle = -c.wheels[w].steer_angle;
            c.wheels[w].steering = -c.wheels[w].steering;
        }
        c.vel_impulse_cache = mirror_x_vec(c.vel_impulse_cache);
    }

    for (int i = 0; i < NUM_BOOST_PADS; ++i) {
        out.boost_pads[pad_sym.mirror_x[i]] = snap.boost_pads[i];
    }

    return out;
}

ArenaSnapshot swap_snapshot_teams(
    const ArenaSnapshot& snap,
    const BoostPadSymmetry& pad_sym) {
    ArenaSnapshot out = snap;
    out.num_blue = snap.num_orange;
    out.num_orange = snap.num_blue;

    out.ball.pos = rot180_vec(snap.ball.pos);
    out.ball.vel = rot180_vec(snap.ball.vel);
    out.ball.ang_vel = rot180_vec(snap.ball.ang_vel);
    out.ball.rot_mat = rot180_mat(snap.ball.rot_mat);
    out.ball.hs_y_target_dir = -snap.ball.hs_y_target_dir;

    auto transform_car = [](const CarSnapshot& src) -> CarSnapshot {
        CarSnapshot c = src;
        c.team = src.team == 0 ? 1 : 0;
        c.pos = rot180_vec(src.pos);
        c.vel = rot180_vec(src.vel);
        c.ang_vel = rot180_vec(src.ang_vel);
        c.rot_mat = rot180_mat(src.rot_mat);
        c.world_contact_normal = rot180_vec(src.world_contact_normal);
        c.ball_hit_rel_pos = rot180_vec(src.ball_hit_rel_pos);
        c.ball_hit_ball_pos = rot180_vec(src.ball_hit_ball_pos);
        c.ball_hit_extra_vel = rot180_vec(src.ball_hit_extra_vel);
        c.vel_impulse_cache = rot180_vec(src.vel_impulse_cache);
        return c;
    };

    // New blue cars come from old orange cars [num_blue .. num_blue + num_orange - 1]
    for (int i = 0; i < snap.num_orange; ++i) {
        out.cars[i] = transform_car(snap.cars[snap.num_blue + i]);
    }
    // New orange cars come from old blue cars [0 .. num_blue - 1]
    for (int i = 0; i < snap.num_blue; ++i) {
        out.cars[snap.num_orange + i] = transform_car(snap.cars[i]);
    }

    for (int i = 0; i < NUM_BOOST_PADS; ++i) {
        out.boost_pads[pad_sym.swap_teams[i]] = snap.boost_pads[i];
    }

    return out;
}

}  // namespace agudo
