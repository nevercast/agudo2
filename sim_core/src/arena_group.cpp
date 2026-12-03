#include "arena_group.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <stdexcept>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#elif defined(__linux__)
#include <pthread.h>
#include <sched.h>
#endif

namespace agudo {

namespace {

std::mutex g_rocketsim_init_mutex;

void pin_current_thread_to_core(int core_id) {
#ifdef __linux__
    cpu_set_t cpuset;
    CPU_ZERO(&cpuset);
    CPU_SET(core_id, &cpuset);
    pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &cpuset);
#elif defined(_WIN32)
    if (core_id >= 0 && core_id < 64) {
        SetThreadAffinityMask(GetCurrentThread(), static_cast<DWORD_PTR>(1ULL << core_id));
    }
#else
    (void)core_id;
#endif
}

}  // namespace

void init_rocketsim(const std::string& collision_meshes_dir, bool silent) {
    std::lock_guard<std::mutex> lock(g_rocketsim_init_mutex);
    if (RocketSim::GetStage() == RocketSim::RocketSimStage::INITIALIZED) {
        return;
    }

    namespace fs = std::filesystem;
    fs::path p(collision_meshes_dir);
    if (!fs::exists(p)) {
        throw std::runtime_error("init_rocketsim: collision mesh path does not exist: " + p.string());
    }
    // Allow callers to pass either `assets` (parent of `soccar/`) or `assets/soccar` directly.
    if (p.filename() == "soccar" && fs::is_directory(p)) {
        p = p.parent_path();
    }
    if (!fs::exists(p / "soccar")) {
        throw std::runtime_error(
            "init_rocketsim: expected `soccar/` subdirectory inside: " + p.string());
    }

    RocketSim::Init(p, silent);
}

SimGroup::SimGroup(const SimConfig& config, uint64_t base_seed)
    : config_(config), base_seed_(base_seed) {
    if (config_.num_arenas <= 0) {
        throw std::invalid_argument("SimConfig.num_arenas must be > 0");
    }
    if (config_.team_size < 1 || config_.team_size > 3) {
        throw std::invalid_argument("SimConfig.team_size must be 1, 2, or 3");
    }
    if (config_.tick_skip <= 0) {
        throw std::invalid_argument("SimConfig.tick_skip must be > 0");
    }
    if (config_.action_delay < 0 || config_.action_delay > config_.tick_skip) {
        throw std::invalid_argument("SimConfig.action_delay must satisfy 0 <= action_delay <= tick_skip");
    }

    if (!config_.collision_meshes_dir.empty()) {
        init_rocketsim(config_.collision_meshes_dir, true);
    } else if (RocketSim::GetStage() != RocketSim::RocketSimStage::INITIALIZED) {
        throw std::runtime_error("SimGroup: RocketSim not initialized and collision_meshes_dir is empty");
    }

    players_per_arena_ = 2 * config_.team_size;
    num_players_ = config_.num_arenas * players_per_arena_;
    max_no_touch_ticks_ = config_.no_touch_seconds > 0.f
                              ? static_cast<int>(std::lround(config_.no_touch_seconds * 120.f))
                              : 0;
    max_episode_ticks_ = config_.max_episode_seconds > 0.f
                             ? static_cast<int>(std::lround(config_.max_episode_seconds * 120.f))
                             : 0;

    int hw = static_cast<int>(std::thread::hardware_concurrency());
    if (hw <= 0) hw = 1;
    num_threads_ = config_.num_threads > 0 ? config_.num_threads : std::max(1, hw / 2);
    num_threads_ = std::clamp(num_threads_, 1, config_.num_arenas);

    // Ensure singleton action table is initialized before worker threads spawn.
    (void)Action90V2::instance();

    arenas_.resize(static_cast<std::size_t>(config_.num_arenas));
    workers_.resize(static_cast<std::size_t>(num_threads_));

    // Static contiguous arena->thread partitioning to eliminate false sharing across CCDs.
    const int base_chunk = config_.num_arenas / num_threads_;
    const int rem = config_.num_arenas % num_threads_;
    int cursor = 0;
    for (int w = 0; w < num_threads_; ++w) {
        const int count = base_chunk + (w < rem ? 1 : 0);
        workers_[w].worker_id = w;
        workers_[w].start_arena = cursor;
        workers_[w].end_arena = cursor + count;
        workers_[w].boot.reserve_players(count * players_per_arena_);
        cursor += count;
    }

    // Spawn persistent worker threads (NUMA first-touch allocation inside CREATE job).
    threads_.reserve(static_cast<std::size_t>(num_threads_));
    for (int w = 0; w < num_threads_; ++w) {
        threads_.emplace_back(&SimGroup::worker_loop, this, w);
    }

    dispatch_job(JobKind::CREATE);
    wait_job();

    // Initialize exact Soccar boost-pad symmetry table from arena 0.
    pad_sym_ = &get_soccar_pad_symmetry(*arenas_[0].arena);
}

SimGroup::~SimGroup() {
    if (job_in_flight_) {
        try {
            wait_job();
        } catch (...) {
        }
    }
    {
        std::lock_guard<std::mutex> lock(work_mutex_);
        stop_workers_ = true;
        ++job_epoch_;
    }
    work_cv_.notify_all();
    for (auto& t : threads_) {
        if (t.joinable()) {
            t.join();
        }
    }
}

void SimGroup::bind_buffers(const GroupBufferPointers& ptrs) {
    if (job_in_flight_) {
        throw std::runtime_error("SimGroup::bind_buffers cannot be called while async step is in flight");
    }
    if (!ptrs.is_complete()) {
        throw std::invalid_argument("SimGroup::bind_buffers received null pointer(s)");
    }
    buffers_ = ptrs;
}

void SimGroup::reset_all() {
    if (!buffers_.is_complete()) {
        throw std::runtime_error("SimGroup::reset_all called before bind_buffers");
    }
    if (job_in_flight_) {
        throw std::runtime_error("SimGroup::reset_all called while async step is in flight");
    }
    std::memset(buffers_.rewards, 0, sizeof(float) * static_cast<std::size_t>(num_players_) * 2);
    std::memset(buffers_.terminals, 0, sizeof(int8_t) * static_cast<std::size_t>(num_players_));
    dispatch_job(JobKind::RESET_ALL);
    wait_job();
}

void SimGroup::step_first_half_async() {
    if (!buffers_.is_complete()) {
        throw std::runtime_error("SimGroup::step_first_half_async called before bind_buffers");
    }
    if (job_in_flight_) {
        throw std::runtime_error("SimGroup::step_first_half_async called while async step is already in flight");
    }
    dispatch_job(JobKind::FIRST_HALF);
}

void SimGroup::step_second_half_async() {
    if (!buffers_.is_complete()) {
        throw std::runtime_error("SimGroup::step_second_half_async called before bind_buffers");
    }
    if (job_in_flight_) {
        throw std::runtime_error("SimGroup::step_second_half_async called while async step is already in flight");
    }
    dispatch_job(JobKind::SECOND_HALF);
}

int SimGroup::sync() {
    if (!job_in_flight_) {
        return 0;
    }
    const JobKind finished = last_dispatched_job_;
    wait_job();

    if (finished != JobKind::SECOND_HALF) {
        return 0;
    }

    // Compact worker-local truncated bootstrap observations into contiguous [0..boot_count).
    int total_boot = 0;
    for (int w = 0; w < num_threads_; ++w) {
        const auto& b = workers_[w].boot;
        if (b.count == 0) continue;
        std::memcpy(
            buffers_.boot_indices + total_boot,
            b.indices.data(),
            sizeof(int32_t) * static_cast<std::size_t>(b.count));
        std::memcpy(
            buffers_.boot_entities + static_cast<std::size_t>(total_boot) * ENTITY_COUNT * ENTITY_DIM,
            b.entities.data(),
            sizeof(float) * static_cast<std::size_t>(b.count) * ENTITY_COUNT * ENTITY_DIM);
        std::memcpy(
            buffers_.boot_entity_mask + static_cast<std::size_t>(total_boot) * ENTITY_COUNT,
            b.entity_mask.data(),
            sizeof(uint8_t) * static_cast<std::size_t>(b.count) * ENTITY_COUNT);
        total_boot += b.count;
    }
    return total_boot;
}

void SimGroup::set_setter_weights(const std::vector<float>& weights) {
    setter_pool_.set_weights(weights);
}

void SimGroup::push_snapshots(std::vector<ArenaSnapshot> snapshots) {
    setter_pool_.push_snapshots(std::move(snapshots));
}

ArenaSnapshot SimGroup::capture_snapshot(int arena_idx) const {
    if (job_in_flight_) {
        throw std::runtime_error("SimGroup::capture_snapshot called while async step is in flight");
    }
    if (arena_idx < 0 || arena_idx >= config_.num_arenas) {
        throw std::out_of_range("SimGroup::capture_snapshot: arena_idx out of range");
    }
    const auto& slot = arenas_[arena_idx];
    return agudo::capture_snapshot(*slot.arena, slot.ordered_cars);
}

void SimGroup::dispatch_job(JobKind kind) {
    worker_exception_ = nullptr;
    remaining_workers_.store(num_threads_, std::memory_order_release);
    last_dispatched_job_ = kind;
    job_in_flight_ = true;
    {
        std::lock_guard<std::mutex> lock(work_mutex_);
        current_job_ = kind;
        ++job_epoch_;
    }
    work_cv_.notify_all();
}

void SimGroup::wait_job() {
    if (!job_in_flight_) return;

    // Brief spin before sleeping on condvar for low-latency sync on dedicated cores.
    for (int spin = 0; spin < 256; ++spin) {
        if (remaining_workers_.load(std::memory_order_acquire) == 0) {
            break;
        }
        std::this_thread::yield();
    }
    if (remaining_workers_.load(std::memory_order_acquire) != 0) {
        std::unique_lock<std::mutex> lock(done_mutex_);
        done_cv_.wait(lock, [this]() {
            return remaining_workers_.load(std::memory_order_acquire) == 0;
        });
    }

    job_in_flight_ = false;
    if (worker_exception_) {
        std::exception_ptr ex = worker_exception_;
        worker_exception_ = nullptr;
        std::rethrow_exception(ex);
    }
}

void SimGroup::worker_loop(int worker_id) {
    if (config_.pin_threads) {
        pin_current_thread_to_core(config_.thread_affinity_offset + worker_id);
    }

    const int start_a = workers_[worker_id].start_arena;
    const int end_a = workers_[worker_id].end_arena;
    uint64_t seen_epoch = 0;

    while (true) {
        JobKind kind = JobKind::NONE;
        {
            std::unique_lock<std::mutex> lock(work_mutex_);
            work_cv_.wait(lock, [&]() { return job_epoch_ != seen_epoch; });
            if (stop_workers_) {
                return;
            }
            seen_epoch = job_epoch_;
            kind = current_job_;
        }

        try {
            switch (kind) {
                case JobKind::CREATE:
                    run_create_chunk(start_a, end_a);
                    break;
                case JobKind::RESET_ALL:
                    run_reset_chunk(start_a, end_a);
                    break;
                case JobKind::FIRST_HALF:
                    run_first_half_chunk(start_a, end_a);
                    break;
                case JobKind::SECOND_HALF:
                    run_second_half_chunk(worker_id, start_a, end_a);
                    break;
                case JobKind::NONE:
                    break;
            }
        } catch (...) {
            std::lock_guard<std::mutex> lock(exc_mutex_);
            if (!worker_exception_) {
                worker_exception_ = std::current_exception();
            }
        }

        if (remaining_workers_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
            std::lock_guard<std::mutex> lock(done_mutex_);
            done_cv_.notify_one();
        }
    }
}

void SimGroup::run_create_chunk(int start_a, int end_a) {
    RocketSim::ArenaConfig arena_cfg{};
    arena_cfg.memWeightMode = config_.light_mem_weight
                                  ? RocketSim::ArenaMemWeightMode::LIGHT
                                  : RocketSim::ArenaMemWeightMode::HEAVY;

    for (int a = start_a; a < end_a; ++a) {
        auto& slot = arenas_[a];
        slot.arena_seed = splitmix64(base_seed_ ^ (static_cast<uint64_t>(a + 1) * 0x9e3779b97f4a7c15ULL));
        slot.rng.seed(slot.arena_seed);

        RocketSim::Math::SetRandomSeed(splitmix64(slot.arena_seed ^ 0x435245415445ULL));
        slot.arena.reset(RocketSim::Arena::Create(RocketSim::GameMode::SOCCAR, arena_cfg, 120.f));
        slot.ordered_cars.clear();
        slot.ordered_cars.reserve(static_cast<std::size_t>(players_per_arena_));

        for (int i = 0; i < config_.team_size; ++i) {
            RocketSim::Car* c = slot.arena->AddCar(RocketSim::Team::BLUE, RocketSim::CAR_CONFIG_OCTANE);
            slot.ordered_cars.push_back(c);
            slot.car_teams[i] = RocketSim::Team::BLUE;
        }
        for (int i = 0; i < config_.team_size; ++i) {
            RocketSim::Car* c = slot.arena->AddCar(RocketSim::Team::ORANGE, RocketSim::CAR_CONFIG_OCTANE);
            slot.ordered_cars.push_back(c);
            slot.car_teams[config_.team_size + i] = RocketSim::Team::ORANGE;
        }
    }
}

void SimGroup::reset_single_arena(int arena_idx) {
    auto& slot = arenas_[arena_idx];
    setter_pool_.reset_arena(*slot.arena, slot.ordered_cars, config_.team_size, *pad_sym_, slot.rng);
    slot.no_touch_ticks = 0;
    slot.episode_ticks = 0;

    RocketSim::CarState car_states[MAX_CARS];
    for (int i = 0; i < players_per_arena_; ++i) {
        car_states[i] = slot.ordered_cars[i]->GetState();
    }
    const RocketSim::BallState ball_state = slot.arena->ball->GetState();
    RocketSim::BoostPadState pad_states[NUM_BOOST_PADS];
    const auto& pads = slot.arena->GetBoostPads();
    for (int k = 0; k < NUM_BOOST_PADS; ++k) {
        pad_states[k] = pads[k]->GetState();
    }

    slot.reward_state.reset(players_per_arena_, car_states, slot.car_teams, ball_state, config_.reward);
    write_obs_and_masks(arena_idx, car_states, ball_state, pad_states);
}

void SimGroup::write_obs_and_masks(
    int arena_idx,
    const RocketSim::CarState* car_states,
    const RocketSim::BallState& ball_state,
    const RocketSim::BoostPadState* pad_states) {
    const auto& slot = arenas_[arena_idx];
    const auto& action_parser = Action90V2::instance();
    const int base_p = arena_idx * players_per_arena_;

    for (int i = 0; i < players_per_arena_; ++i) {
        const std::size_t p = static_cast<std::size_t>(base_p + i);
        build_entity_obs_for_player(
            i,
            players_per_arena_,
            car_states,
            slot.car_teams,
            ball_state,
            pad_states,
            *pad_sym_,
            buffers_.entities + p * ENTITY_COUNT * ENTITY_DIM,
            buffers_.entity_mask + p * ENTITY_COUNT);
        action_parser.write_action_mask(
            car_states[i],
            buffers_.action_mask + p * NUM_ACTIONS_90V2);
    }
}

void SimGroup::run_reset_chunk(int start_a, int end_a) {
    for (int a = start_a; a < end_a; ++a) {
        reset_single_arena(a);
    }
}

void SimGroup::run_first_half_chunk(int start_a, int end_a) {
    const int delay = config_.action_delay;
    for (int a = start_a; a < end_a; ++a) {
        auto& slot = arenas_[a];
        slot.step_counter++;
        slot.step_start_tick = slot.arena->tickCount;
        if (delay > 0) {
            RocketSim::Math::SetRandomSeed(
                splitmix64(slot.arena_seed ^ (slot.step_counter * 0x5354455031ULL)));
            slot.arena->Step(delay);
        }
    }
}

void SimGroup::run_second_half_chunk(int worker_id, int start_a, int end_a) {
    const int rem_ticks = config_.tick_skip - config_.action_delay;
    const auto& action_parser = Action90V2::instance();
    auto& boot = workers_[worker_id].boot;
    boot.count = 0;

    for (int a = start_a; a < end_a; ++a) {
        auto& slot = arenas_[a];
        const int base_p = a * players_per_arena_;

        RocketSim::Math::SetRandomSeed(
            splitmix64(slot.arena_seed ^ (slot.step_counter * 0x5354455032ULL)));

        for (int i = 0; i < players_per_arena_; ++i) {
            if (config_.use_direct_controls) {
                if (buffers_.controls == nullptr) {
                    throw std::runtime_error("SimGroup: use_direct_controls=true requires controls buffer");
                }
                const float* c = buffers_.controls + static_cast<std::size_t>(base_p + i) * 8;
                RocketSim::CarControls cc{};
                cc.throttle = std::clamp(c[0], -1.f, 1.f);
                cc.steer = std::clamp(c[1], -1.f, 1.f);
                cc.pitch = std::clamp(c[2], -1.f, 1.f);
                cc.yaw = std::clamp(c[3], -1.f, 1.f);
                cc.roll = std::clamp(c[4], -1.f, 1.f);
                cc.jump = c[5] > 0.5f;
                cc.boost = c[6] > 0.5f;
                cc.handbrake = c[7] > 0.5f;
                slot.ordered_cars[i]->controls = cc;
            } else {
                const int32_t act_idx = buffers_.actions[base_p + i];
                if (act_idx < 0 || act_idx >= NUM_ACTIONS_90V2) {
                    throw std::out_of_range("SimGroup: action index out of [0, 90) range");
                }
                slot.ordered_cars[i]->controls = action_parser.to_controls(act_idx);
            }
        }

        if (rem_ticks > 0) {
            slot.arena->Step(rem_ticks);
        }

        RocketSim::CarState car_states[MAX_CARS];
        bool touched_step[MAX_CARS]{};
        bool any_touch = false;
        for (int i = 0; i < players_per_arena_; ++i) {
            car_states[i] = slot.ordered_cars[i]->GetState();
            const bool touched = car_states[i].ballHitInfo.isValid &&
                                 car_states[i].ballHitInfo.tickCountWhenHit >= slot.step_start_tick;
            touched_step[i] = touched;
            any_touch = any_touch || touched;
        }
        const RocketSim::BallState ball_state = slot.arena->ball->GetState();
        RocketSim::BoostPadState pad_states[NUM_BOOST_PADS];
        const auto& pads = slot.arena->GetBoostPads();
        for (int k = 0; k < NUM_BOOST_PADS; ++k) {
            pad_states[k] = pads[k]->GetState();
        }

        slot.episode_ticks += config_.tick_skip;
        slot.no_touch_ticks = any_touch ? 0 : (slot.no_touch_ticks + config_.tick_skip);

        const bool goal_scored = slot.arena->IsBallScored();
        int8_t term = TERMINAL_NOT_TERMINAL;
        if (goal_scored) {
            term = TERMINAL_NORMAL;
        } else if ((max_no_touch_ticks_ > 0 && slot.no_touch_ticks >= max_no_touch_ticks_) ||
                   (max_episode_ticks_ > 0 && slot.episode_ticks >= max_episode_ticks_)) {
            term = TERMINAL_TRUNCATED;
        }

        slot.reward_state.compute(
            players_per_arena_,
            car_states,
            slot.car_teams,
            touched_step,
            ball_state,
            goal_scored,
            term,
            config_.reward,
            buffers_.rewards + static_cast<std::size_t>(base_p) * 2);

        for (int i = 0; i < players_per_arena_; ++i) {
            buffers_.terminals[base_p + i] = term;
        }

        if (term == TERMINAL_TRUNCATED) {
            // Capture pre-reset bootstrap observations strictly for truncated players.
            for (int i = 0; i < players_per_arena_; ++i) {
                const int b_idx = boot.count++;
                boot.indices[b_idx] = base_p + i;
                build_entity_obs_for_player(
                    i,
                    players_per_arena_,
                    car_states,
                    slot.car_teams,
                    ball_state,
                    pad_states,
                    *pad_sym_,
                    boot.entities.data() + static_cast<std::size_t>(b_idx) * ENTITY_COUNT * ENTITY_DIM,
                    boot.entity_mask.data() + static_cast<std::size_t>(b_idx) * ENTITY_COUNT);
            }
        }

        if (term != TERMINAL_NOT_TERMINAL) {
            // Auto-reset arena and write fresh next-episode obs & action masks.
            reset_single_arena(a);
        } else {
            write_obs_and_masks(a, car_states, ball_state, pad_states);
        }
    }
}

}  // namespace agudo
