#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <cstdint>
#include <cstring>
#include <stdexcept>

#include "action_90v2.hpp"
#include "arena_group.hpp"
#include "obs_entity.hpp"
#include "rewards.hpp"
#include "snapshot.hpp"

namespace nb = nanobind;
using namespace agudo;

namespace {

template <typename T>
T* ptr_from_addr(uintptr_t addr) {
    return reinterpret_cast<T*>(addr);
}

nb::bytes snapshot_to_bytes(const ArenaSnapshot& snap) {
    return nb::bytes(reinterpret_cast<const char*>(&snap), sizeof(ArenaSnapshot));
}

ArenaSnapshot snapshot_from_bytes(const nb::bytes& b) {
    if (b.size() != sizeof(ArenaSnapshot)) {
        throw std::invalid_argument("ArenaSnapshot byte size mismatch");
    }
    ArenaSnapshot snap{};
    std::memcpy(&snap, b.c_str(), sizeof(ArenaSnapshot));
    return snap;
}

nb::dict arena_state_dict(const SimGroup& grp, int arena_idx) {
    const ArenaSnapshot snap = grp.capture_snapshot(arena_idx);
    const BoostPadSymmetry& sym = grp.pad_symmetry();

    auto vec3_tuple = [](const Vec3Pod& v) {
        return nb::make_tuple(v.x, v.y, v.z);
    };

    nb::dict ball;
    ball["pos"] = vec3_tuple(snap.ball.pos);
    ball["vel"] = vec3_tuple(snap.ball.vel);
    ball["ang_vel"] = vec3_tuple(snap.ball.ang_vel);

    nb::list cars;
    const int n_cars = static_cast<int>(snap.num_blue) + snap.num_orange;
    for (int i = 0; i < n_cars; ++i) {
        const CarSnapshot& c = snap.cars[i];
        nb::dict cd;
        cd["team"] = static_cast<int>(c.team);
        cd["pos"] = vec3_tuple(c.pos);
        cd["vel"] = vec3_tuple(c.vel);
        cd["ang_vel"] = vec3_tuple(c.ang_vel);
        cd["forward"] = vec3_tuple(c.rot_mat.forward);
        cd["right"] = vec3_tuple(c.rot_mat.right);
        cd["up"] = vec3_tuple(c.rot_mat.up);
        cd["boost"] = c.boost;
        cd["is_on_ground"] = c.is_on_ground != 0;
        cd["has_jumped"] = c.has_jumped != 0;
        cd["has_double_jumped"] = c.has_double_jumped != 0;
        cd["has_flipped"] = c.has_flipped != 0;
        cd["is_demoed"] = c.is_demoed != 0;
        cd["demo_respawn_timer"] = c.demo_respawn_timer;
        cd["air_time_since_jump"] = c.air_time_since_jump;
        // RocketSim HasFlipOrJump exact condition:
        // on_ground || !has_jumped || (!has_double_jumped && !has_flipped && air_time_since_jump < 1.25f)
        const bool has_flip_or_jump =
            (c.is_on_ground != 0) || (c.has_jumped == 0) ||
            ((c.has_double_jumped == 0) && (c.has_flipped == 0) &&
             c.air_time_since_jump < RocketSim::RLConst::DOUBLEJUMP_MAX_DELAY);
        cd["has_flip_or_jump"] = has_flip_or_jump;
        cd["last_controls"] = nb::make_tuple(
            c.last_controls.throttle,
            c.last_controls.steer,
            c.last_controls.pitch,
            c.last_controls.yaw,
            c.last_controls.roll,
            static_cast<float>(c.last_controls.jump),
            static_cast<float>(c.last_controls.boost),
            static_cast<float>(c.last_controls.handbrake));
        cars.append(cd);
    }

    nb::list pads;
    for (int k = 0; k < NUM_BOOST_PADS; ++k) {
        nb::dict pd;
        pd["pos"] = vec3_tuple(sym.positions[k]);
        pd["is_big"] = sym.is_big[k] != 0;
        pd["is_active"] = snap.boost_pads[k].is_active != 0;
        pd["cooldown"] = snap.boost_pads[k].cooldown;
        pads.append(pd);
    }

    nb::dict out;
    out["tick_count"] = snap.tick_count;
    out["ball"] = ball;
    out["cars"] = cars;
    out["boost_pads"] = pads;
    return out;
}

}  // namespace

NB_MODULE(_sim_core, m) {
    m.doc() = "Thin C++20 RocketSim simulation core for agudo2 (zero Torch/CUDA linkage)";

    m.attr("ENTITY_COUNT") = ENTITY_COUNT;
    m.attr("ENTITY_DIM") = ENTITY_DIM;
    m.attr("NUM_ACTIONS") = NUM_ACTIONS_90V2;
    m.attr("MAX_CARS") = MAX_CARS;
    m.attr("NUM_BOOST_PADS") = NUM_BOOST_PADS;
    m.attr("TERMINAL_NOT_TERMINAL") = static_cast<int>(TERMINAL_NOT_TERMINAL);
    m.attr("TERMINAL_NORMAL") = static_cast<int>(TERMINAL_NORMAL);
    m.attr("TERMINAL_TRUNCATED") = static_cast<int>(TERMINAL_TRUNCATED);
    m.attr("SNAPSHOT_BYTES") = sizeof(ArenaSnapshot);

    m.def("init_rocketsim", &init_rocketsim,
          nb::arg("collision_meshes_dir"),
          nb::arg("silent") = true,
          nb::call_guard<nb::gil_scoped_release>());

    m.def("mirror_snapshot", [](const ArenaSnapshot& snap) {
        return mirror_snapshot_left_right(snap, get_default_soccar_pad_symmetry());
    }, nb::arg("snapshot"));

    m.def("swap_snapshot_teams", [](const ArenaSnapshot& snap) {
        return swap_snapshot_teams(snap, get_default_soccar_pad_symmetry());
    }, nb::arg("snapshot"));

    m.def("fill_obs_from_snapshot", [](const ArenaSnapshot& snap,
                                       int ego_idx,
                                       uintptr_t out_entities_ptr,
                                       uintptr_t out_mask_ptr) {
        const int n_players = static_cast<int>(snap.num_blue) + snap.num_orange;
        if (ego_idx < 0 || ego_idx >= n_players) {
            throw std::out_of_range("fill_obs_from_snapshot: ego_idx out of range");
        }
        build_entity_obs_from_snapshot(
            snap,
            ego_idx,
            get_default_soccar_pad_symmetry(),
            ptr_from_addr<float>(out_entities_ptr),
            ptr_from_addr<uint8_t>(out_mask_ptr));
    }, nb::arg("snapshot"), nb::arg("ego_idx"), nb::arg("out_entities_ptr"), nb::arg("out_mask_ptr"));

    m.def("snapshot_summary", [](const ArenaSnapshot& snap) {
        nb::dict d;
        d["num_blue"] = static_cast<int>(snap.num_blue);
        d["num_orange"] = static_cast<int>(snap.num_orange);
        d["tick_count"] = snap.tick_count;
        d["ball_pos"] = nb::make_tuple(snap.ball.pos.x, snap.ball.pos.y, snap.ball.pos.z);
        d["ball_vel"] = nb::make_tuple(snap.ball.vel.x, snap.ball.vel.y, snap.ball.vel.z);
        nb::list car_pos;
        const int n = static_cast<int>(snap.num_blue) + snap.num_orange;
        for (int i = 0; i < n; ++i) {
            car_pos.append(nb::make_tuple(snap.cars[i].pos.x, snap.cars[i].pos.y, snap.cars[i].pos.z));
        }
        d["car_pos"] = car_pos;
        return d;
    }, nb::arg("snapshot"));

    m.def("build_snapshot_from_state", [](int num_blue,
                                          int num_orange,
                                          uint64_t tick_count,
                                          nb::tuple ball_pos,
                                          nb::tuple ball_vel,
                                          nb::tuple ball_ang_vel,
                                          nb::list cars,
                                          nb::list boost_pads) {
        if (num_blue < 1 || num_blue > 3 || num_orange < 1 || num_orange > 3) {
            throw std::invalid_argument("build_snapshot_from_state: team sizes must be 1..3");
        }
        if (static_cast<int>(cars.size()) != num_blue + num_orange) {
            throw std::invalid_argument("build_snapshot_from_state: cars length mismatch");
        }
        ArenaSnapshot snap;
        std::memset(&snap, 0, sizeof(snap));
        snap.version = 1;
        snap.num_blue = static_cast<uint8_t>(num_blue);
        snap.num_orange = static_cast<uint8_t>(num_orange);
        snap.tick_count = tick_count;

        auto parse_vec = [](const nb::tuple& t) -> Vec3Pod {
            return Vec3Pod{nb::cast<float>(t[0]), nb::cast<float>(t[1]), nb::cast<float>(t[2])};
        };
        snap.ball.pos = parse_vec(ball_pos);
        snap.ball.vel = parse_vec(ball_vel);
        snap.ball.ang_vel = parse_vec(ball_ang_vel);
        snap.ball.rot_mat = Mat3Pod{Vec3Pod{1, 0, 0}, Vec3Pod{0, 1, 0}, Vec3Pod{0, 0, 1}};

        for (std::size_t i = 0; i < cars.size(); ++i) {
            nb::dict cd = nb::cast<nb::dict>(cars[i]);
            CarSnapshot& dst = snap.cars[i];
            dst.team = static_cast<uint8_t>(nb::cast<int>(cd["team"]));
            dst.active = 1;
            dst.pos = parse_vec(nb::cast<nb::tuple>(cd["pos"]));
            dst.vel = parse_vec(nb::cast<nb::tuple>(cd["vel"]));
            dst.ang_vel = parse_vec(nb::cast<nb::tuple>(cd["ang_vel"]));
            if (cd.contains("forward") && cd.contains("right") && cd.contains("up")) {
                dst.rot_mat.forward = parse_vec(nb::cast<nb::tuple>(cd["forward"]));
                dst.rot_mat.right = parse_vec(nb::cast<nb::tuple>(cd["right"]));
                dst.rot_mat.up = parse_vec(nb::cast<nb::tuple>(cd["up"]));
            } else {
                const float yaw = cd.contains("yaw") ? nb::cast<float>(cd["yaw"]) : 0.f;
                const float pitch = cd.contains("pitch") ? nb::cast<float>(cd["pitch"]) : 0.f;
                const float roll = cd.contains("roll") ? nb::cast<float>(cd["roll"]) : 0.f;
                const auto rm = RocketSim::Angle(yaw, pitch, roll).ToRotMat();
                dst.rot_mat.forward = Vec3Pod{rm.forward.x, rm.forward.y, rm.forward.z};
                dst.rot_mat.right = Vec3Pod{rm.right.x, rm.right.y, rm.right.z};
                dst.rot_mat.up = Vec3Pod{rm.up.x, rm.up.y, rm.up.z};
            }
            dst.boost = cd.contains("boost") ? nb::cast<float>(cd["boost"]) : 33.333333f;
            dst.is_on_ground = (!cd.contains("is_on_ground") || nb::cast<bool>(cd["is_on_ground"])) ? 1 : 0;
            dst.has_jumped = (cd.contains("has_jumped") && nb::cast<bool>(cd["has_jumped"])) ? 1 : 0;
            dst.has_double_jumped = (cd.contains("has_double_jumped") && nb::cast<bool>(cd["has_double_jumped"])) ? 1 : 0;
            dst.has_flipped = (cd.contains("has_flipped") && nb::cast<bool>(cd["has_flipped"])) ? 1 : 0;
            dst.is_demoed = (cd.contains("is_demoed") && nb::cast<bool>(cd["is_demoed"])) ? 1 : 0;
            dst.demo_respawn_timer = cd.contains("demo_respawn_timer") ? nb::cast<float>(cd["demo_respawn_timer"]) : 0.f;
            dst.is_supersonic = (cd.contains("is_supersonic") && nb::cast<bool>(cd["is_supersonic"])) ? 1 : 0;
        }

        // Default all 34 pads active unless explicit list of (is_active, cooldown) supplied
        for (int k = 0; k < NUM_BOOST_PADS; ++k) {
            snap.boost_pads[k].is_active = 1;
            snap.boost_pads[k].cooldown = 0.f;
        }
        const std::size_t n_pads = std::min<std::size_t>(boost_pads.size(), NUM_BOOST_PADS);
        for (std::size_t k = 0; k < n_pads; ++k) {
            nb::tuple pt = nb::cast<nb::tuple>(boost_pads[k]);
            snap.boost_pads[k].is_active = nb::cast<bool>(pt[0]) ? 1 : 0;
            snap.boost_pads[k].cooldown = nb::cast<float>(pt[1]);
        }
        return snap;
    }, nb::arg("num_blue"), nb::arg("num_orange"), nb::arg("tick_count"),
       nb::arg("ball_pos"), nb::arg("ball_vel"), nb::arg("ball_ang_vel"),
       nb::arg("cars"), nb::arg("boost_pads") = nb::list());

    nb::class_<RewardConfig>(m, "RewardConfig")
        .def(nb::init<>())
        .def_rw("goal_weight", &RewardConfig::goal_weight)
        .def_rw("first_touch_weight", &RewardConfig::first_touch_weight)
        .def_rw("touch_weight", &RewardConfig::touch_weight)
        .def_rw("target_distance_weight", &RewardConfig::target_distance_weight)
        .def_rw("ball_progress_weight", &RewardConfig::ball_progress_weight)
        .def_rw("vel_to_ball_weight", &RewardConfig::vel_to_ball_weight)
        .def_rw("vel_ball_to_goal_weight", &RewardConfig::vel_ball_to_goal_weight)
        .def_rw("face_ball_weight", &RewardConfig::face_ball_weight)
        .def_rw("touch_accel_weight", &RewardConfig::touch_accel_weight)
        .def_rw("aerial_touch_weight", &RewardConfig::aerial_touch_weight)
        .def_rw("boost_pickup_weight", &RewardConfig::boost_pickup_weight)
        .def_rw("normalization_distance", &RewardConfig::normalization_distance)
        .def_rw("potential_gamma", &RewardConfig::potential_gamma);

    nb::class_<SimConfig>(m, "SimConfig")
        .def(nb::init<>())
        .def_rw("num_arenas", &SimConfig::num_arenas)
        .def_rw("team_size", &SimConfig::team_size)
        .def_rw("num_threads", &SimConfig::num_threads)
        .def_rw("tick_skip", &SimConfig::tick_skip)
        .def_rw("action_delay", &SimConfig::action_delay)
        .def_rw("no_touch_seconds", &SimConfig::no_touch_seconds)
        .def_rw("max_episode_seconds", &SimConfig::max_episode_seconds)
        .def_rw("reward", &SimConfig::reward)
        .def_rw("collision_meshes_dir", &SimConfig::collision_meshes_dir)
        .def_rw("pin_threads", &SimConfig::pin_threads)
        .def_rw("thread_affinity_offset", &SimConfig::thread_affinity_offset)
        .def_rw("light_mem_weight", &SimConfig::light_mem_weight)
        .def_rw("use_direct_controls", &SimConfig::use_direct_controls);

    nb::class_<GroupBufferPointers>(m, "GroupBufferPointers")
        .def(nb::init<>())
        .def("set_ptrs", [](GroupBufferPointers& self,
                            uintptr_t entities,
                            uintptr_t entity_mask,
                            uintptr_t action_mask,
                            uintptr_t actions,
                            uintptr_t rewards,
                            uintptr_t terminals,
                            uintptr_t boot_indices,
                            uintptr_t boot_entities,
                            uintptr_t boot_entity_mask,
                            uintptr_t controls) {
            self.entities = ptr_from_addr<float>(entities);
            self.entity_mask = ptr_from_addr<uint8_t>(entity_mask);
            self.action_mask = ptr_from_addr<uint8_t>(action_mask);
            self.actions = ptr_from_addr<const int32_t>(actions);
            self.controls = controls ? ptr_from_addr<const float>(controls) : nullptr;
            self.rewards = ptr_from_addr<float>(rewards);
            self.terminals = ptr_from_addr<int8_t>(terminals);
            self.boot_indices = ptr_from_addr<int32_t>(boot_indices);
            self.boot_entities = ptr_from_addr<float>(boot_entities);
            self.boot_entity_mask = ptr_from_addr<uint8_t>(boot_entity_mask);
        },
             nb::arg("entities"),
             nb::arg("entity_mask"),
             nb::arg("action_mask"),
             nb::arg("actions"),
             nb::arg("rewards"),
             nb::arg("terminals"),
             nb::arg("boot_indices"),
             nb::arg("boot_entities"),
             nb::arg("boot_entity_mask"),
             nb::arg("controls") = uintptr_t{0});

    nb::class_<ArenaSnapshot>(m, "ArenaSnapshot")
        .def(nb::init<>())
        .def_ro("version", &ArenaSnapshot::version)
        .def_ro("num_blue", &ArenaSnapshot::num_blue)
        .def_ro("num_orange", &ArenaSnapshot::num_orange)
        .def_ro("tick_count", &ArenaSnapshot::tick_count)
        .def("to_bytes", &snapshot_to_bytes)
        .def_static("from_bytes", &snapshot_from_bytes);

    nb::class_<SimGroup>(m, "SimGroup")
        .def(nb::init<const SimConfig&, uint64_t>(),
             nb::arg("config"),
             nb::arg("base_seed") = 1ULL,
             nb::call_guard<nb::gil_scoped_release>())
        .def("bind_buffers", &SimGroup::bind_buffers, nb::arg("ptrs"))
        .def("reset_all", &SimGroup::reset_all, nb::call_guard<nb::gil_scoped_release>())
        .def("step_first_half_async", &SimGroup::step_first_half_async, nb::call_guard<nb::gil_scoped_release>())
        .def("step_second_half_async", &SimGroup::step_second_half_async, nb::call_guard<nb::gil_scoped_release>())
        .def("sync", &SimGroup::sync, nb::call_guard<nb::gil_scoped_release>())
        .def("set_setter_weights", &SimGroup::set_setter_weights, nb::arg("weights"))
        .def("push_snapshots", &SimGroup::push_snapshots, nb::arg("snapshots"))
        .def("capture_snapshot", &SimGroup::capture_snapshot, nb::arg("arena_idx"))
        .def("get_arena_state", &arena_state_dict, nb::arg("arena_idx"))
        .def_prop_ro("num_arenas", &SimGroup::num_arenas)
        .def_prop_ro("team_size", &SimGroup::team_size)
        .def_prop_ro("players_per_arena", &SimGroup::players_per_arena)
        .def_prop_ro("num_players", &SimGroup::num_players)
        .def_prop_ro("num_threads", &SimGroup::num_threads);
}
