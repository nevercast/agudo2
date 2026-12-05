use rocketsim::{BallState, CarState, Team};

use crate::snapshot::{ArenaSnapshot, BoostPadSymmetry, MAX_CARS, NUM_BOOST_PADS, Vec3Pod};

pub const ENTITY_COUNT: usize = 42;
pub const ENTITY_DIM: usize = 26;

pub const SLOT_EGO: usize = 0;
pub const SLOT_BALL: usize = 1;
pub const SLOT_TEAMMATES_START: usize = 2;
pub const MAX_TEAMMATES: usize = 2;
pub const SLOT_OPPONENTS_START: usize = 4;
pub const MAX_OPPONENTS: usize = 3;
pub const SLOT_CONTEXT: usize = 7;
pub const SLOT_PADS_START: usize = 8;

const INV_SIDE_WALL_X: f32 = 1.0 / 4096.0;
const INV_BACK_WALL_Y: f32 = 1.0 / 5120.0;
const INV_CEILING_Z: f32 = 1.0 / 2044.0;
const INV_CAR_MAX_SPEED: f32 = 1.0 / 2300.0;
const INV_BALL_MAX_SPEED: f32 = 1.0 / 6000.0;
const INV_CAR_MAX_ANG_VEL: f32 = 1.0 / 5.5;
const INV_BALL_MAX_ANG_VEL: f32 = 1.0 / 6.0;
const INV_FIELD_DIAG: f32 = 1.0 / 10240.0;
const BACK_WALL_Y: f32 = 5120.0;
const GOAL_CENTER_Z: f32 = 642.775 * 0.5;

#[derive(Clone, Copy)]
struct Vec3f {
    x: f32,
    y: f32,
    z: f32,
}

impl Vec3f {
    #[inline]
    const fn canon_xy(self, flip_xy: bool) -> Self {
        if flip_xy {
            Self {
                x: -self.x,
                y: -self.y,
                z: self.z,
            }
        } else {
            self
        }
    }

    #[inline]
    const fn sub(self, rhs: Self) -> Self {
        Self {
            x: self.x - rhs.x,
            y: self.y - rhs.y,
            z: self.z - rhs.z,
        }
    }

    #[inline]
    fn length(self) -> f32 {
        (self.x * self.x + self.y * self.y + self.z * self.z).sqrt()
    }

    #[inline]
    fn dot(self, rhs: Self) -> f32 {
        self.x * rhs.x + self.y * rhs.y + self.z * rhs.z
    }

    #[inline]
    fn to_ego_local(self, fwd: Self, right: Self, up: Self) -> Self {
        Self {
            x: self.dot(fwd),
            y: self.dot(right),
            z: self.dot(up),
        }
    }
}

#[inline]
const fn vec3f_from_pod(v: Vec3Pod) -> Vec3f {
    Vec3f {
        x: v.x,
        y: v.y,
        z: v.z,
    }
}

#[derive(Clone, Copy)]
struct CarObsView {
    team: Team,
    pos: Vec3f,
    vel: Vec3f,
    ang_vel: Vec3f,
    forward: Vec3f,
    right: Vec3f,
    up: Vec3f,
    boost: f32,
    is_on_ground: bool,
    has_flip_or_jump: bool,
    is_demoed: bool,
    demo_respawn_timer: f32,
    is_supersonic: bool,
    has_jumped: bool,
    has_double_jumped: bool,
    has_flipped: bool,
    is_jumping: bool,
    is_flipping: bool,
    is_auto_flipping: bool,
    jump_time: f32,
    flip_time: f32,
    air_time_since_jump: f32,
    handbrake_val: f32,
    last_throttle: f32,
    last_steer: f32,
    last_pitch: f32,
    last_yaw: f32,
    last_roll: f32,
    last_boost: bool,
    last_jump: bool,
    last_handbrake: bool,
}

#[derive(Clone, Copy)]
pub struct PadObsView {
    pub is_active: bool,
    pub cooldown: f32,
}

impl Default for CarObsView {
    fn default() -> Self {
        Self {
            team: Team::Blue,
            pos: Vec3f {
                x: 0.0,
                y: 0.0,
                z: 0.0,
            },
            vel: Vec3f {
                x: 0.0,
                y: 0.0,
                z: 0.0,
            },
            ang_vel: Vec3f {
                x: 0.0,
                y: 0.0,
                z: 0.0,
            },
            forward: Vec3f {
                x: 1.0,
                y: 0.0,
                z: 0.0,
            },
            right: Vec3f {
                x: 0.0,
                y: 1.0,
                z: 0.0,
            },
            up: Vec3f {
                x: 0.0,
                y: 0.0,
                z: 1.0,
            },
            boost: 0.0,
            is_on_ground: false,
            has_flip_or_jump: false,
            is_demoed: false,
            demo_respawn_timer: 0.0,
            is_supersonic: false,
            has_jumped: false,
            has_double_jumped: false,
            has_flipped: false,
            is_jumping: false,
            is_flipping: false,
            is_auto_flipping: false,
            jump_time: 0.0,
            flip_time: 0.0,
            air_time_since_jump: 0.0,
            handbrake_val: 0.0,
            last_throttle: 0.0,
            last_steer: 0.0,
            last_pitch: 0.0,
            last_yaw: 0.0,
            last_roll: 0.0,
            last_boost: false,
            last_jump: false,
            last_handbrake: false,
        }
    }
}

impl Default for PadObsView {
    fn default() -> Self {
        Self {
            is_active: true,
            cooldown: 0.0,
        }
    }
}

#[inline]
fn write_car_token(
    dst: &mut [f32],
    cs: &CarObsView,
    ego_pos: Vec3f,
    ego_fwd: Vec3f,
    ego_right: Vec3f,
    ego_up: Vec3f,
    is_ego: bool,
    flip_xy: bool,
) {
    let pos = cs.pos.canon_xy(flip_xy);
    let rel = pos.sub(ego_pos);
    let vel = cs.vel.canon_xy(flip_xy);
    let fwd = cs.forward.canon_xy(flip_xy);
    let up = cs.up.canon_xy(flip_xy);
    let ang = cs.ang_vel.canon_xy(flip_xy);

    dst[0] = pos.x * INV_SIDE_WALL_X;
    dst[1] = pos.y * INV_BACK_WALL_Y;
    dst[2] = pos.z * INV_CEILING_Z;

    if is_ego {
        let v_loc = vel.to_ego_local(ego_fwd, ego_right, ego_up);
        dst[3] = v_loc.x * INV_CAR_MAX_SPEED;
        dst[4] = v_loc.y * INV_CAR_MAX_SPEED;
        dst[5] = v_loc.z * INV_CAR_MAX_SPEED;
    } else {
        let rel_loc = rel.to_ego_local(ego_fwd, ego_right, ego_up);
        dst[3] = rel_loc.x * INV_SIDE_WALL_X;
        dst[4] = rel_loc.y * INV_SIDE_WALL_X;
        dst[5] = rel_loc.z * INV_CEILING_Z;
    }

    dst[6] = vel.x * INV_CAR_MAX_SPEED;
    dst[7] = vel.y * INV_CAR_MAX_SPEED;
    dst[8] = vel.z * INV_CAR_MAX_SPEED;

    dst[9] = fwd.x;
    dst[10] = fwd.y;
    dst[11] = fwd.z;

    dst[12] = up.x;
    dst[13] = up.y;
    dst[14] = up.z;

    dst[15] = ang.x * INV_CAR_MAX_ANG_VEL;
    dst[16] = ang.y * INV_CAR_MAX_ANG_VEL;
    dst[17] = ang.z * INV_CAR_MAX_ANG_VEL;

    dst[18] = cs.boost * 0.01;
    dst[19] = if cs.is_on_ground { 1.0 } else { 0.0 };
    dst[20] = if cs.has_flip_or_jump { 1.0 } else { 0.0 };
    dst[21] = if cs.is_demoed { 1.0 } else { 0.0 };
    dst[22] = cs.demo_respawn_timer / 3.0;
    dst[23] = if cs.is_supersonic { 1.0 } else { 0.0 };
    dst[24] = if cs.has_jumped { 1.0 } else { 0.0 };
    dst[25] = if cs.is_flipping { 1.0 } else { 0.0 };
}

fn build_entity_obs_with_views(
    ego_idx: usize,
    cars: &[CarObsView],
    ball_pos_raw: Vec3f,
    ball_vel_raw: Vec3f,
    ball_ang_raw: Vec3f,
    pad_states_canon: &[PadObsView; NUM_BOOST_PADS],
    pad_sym: &BoostPadSymmetry,
    out_entities: &mut [f32],
    out_mask: &mut [u8],
) {
    debug_assert_eq!(out_entities.len(), ENTITY_COUNT * ENTITY_DIM);
    debug_assert_eq!(out_mask.len(), ENTITY_COUNT);
    out_entities.fill(0.0);
    out_mask.fill(0);

    let ego = &cars[ego_idx];
    let ego_team = ego.team;
    let flip_xy = ego_team == Team::Orange;
    let ego_pos = ego.pos.canon_xy(flip_xy);
    let ego_vel = ego.vel.canon_xy(flip_xy);
    let ego_fwd = ego.forward.canon_xy(flip_xy);
    let ego_right = ego.right.canon_xy(flip_xy);
    let ego_up = ego.up.canon_xy(flip_xy);

    // Slot 0: Ego car
    write_car_token(
        &mut out_entities[SLOT_EGO * ENTITY_DIM..(SLOT_EGO + 1) * ENTITY_DIM],
        ego,
        ego_pos,
        ego_fwd,
        ego_right,
        ego_up,
        true,
        flip_xy,
    );
    out_mask[SLOT_EGO] = 1;

    // Slot 1: Ball
    let ball_pos = ball_pos_raw.canon_xy(flip_xy);
    let ball_vel = ball_vel_raw.canon_xy(flip_xy);
    let ball_ang = ball_ang_raw.canon_xy(flip_xy);
    let ball_rel_pos = ball_pos.sub(ego_pos);
    let ball_rel_vel = ball_vel.sub(ego_vel);
    let ball_loc_pos = ball_rel_pos.to_ego_local(ego_fwd, ego_right, ego_up);
    let ball_loc_vel = ball_rel_vel.to_ego_local(ego_fwd, ego_right, ego_up);
    let ball_dist = ball_rel_pos.length();
    let inv_ball_dist = 1.0 / (ball_dist + 1e-3);
    let opp_goal = Vec3f {
        x: 0.0,
        y: BACK_WALL_Y,
        z: GOAL_CENTER_Z,
    };
    let own_goal = Vec3f {
        x: 0.0,
        y: -BACK_WALL_Y,
        z: GOAL_CENTER_Z,
    };
    let ball_to_opp = opp_goal.sub(ball_pos);

    {
        let dst = &mut out_entities[SLOT_BALL * ENTITY_DIM..(SLOT_BALL + 1) * ENTITY_DIM];
        dst[0] = ball_pos.x * INV_SIDE_WALL_X;
        dst[1] = ball_pos.y * INV_BACK_WALL_Y;
        dst[2] = ball_pos.z * INV_CEILING_Z;

        dst[3] = ball_loc_pos.x * INV_SIDE_WALL_X;
        dst[4] = ball_loc_pos.y * INV_SIDE_WALL_X;
        dst[5] = ball_loc_pos.z * INV_CEILING_Z;

        dst[6] = ball_vel.x * INV_CAR_MAX_SPEED;
        dst[7] = ball_vel.y * INV_CAR_MAX_SPEED;
        dst[8] = ball_vel.z * INV_CAR_MAX_SPEED;

        dst[9] = ball_loc_vel.x * INV_CAR_MAX_SPEED;
        dst[10] = ball_loc_vel.y * INV_CAR_MAX_SPEED;
        dst[11] = ball_loc_vel.z * INV_CAR_MAX_SPEED;

        dst[12] = ball_ang.x * INV_BALL_MAX_ANG_VEL;
        dst[13] = ball_ang.y * INV_BALL_MAX_ANG_VEL;
        dst[14] = ball_ang.z * INV_BALL_MAX_ANG_VEL;

        dst[15] = ball_to_opp.x * INV_SIDE_WALL_X;
        dst[16] = ball_to_opp.y * INV_BACK_WALL_Y;
        dst[17] = ball_to_opp.z * INV_CEILING_Z;

        dst[18] = ball_loc_pos.x * inv_ball_dist;
        dst[19] = ball_loc_pos.y * inv_ball_dist;
        dst[20] = ball_loc_pos.z * inv_ball_dist;

        dst[21] = ball_vel.length() * INV_BALL_MAX_SPEED;
        dst[22] = ball_dist * INV_FIELD_DIAG;
        dst[23] = 1.0;
        out_mask[SLOT_BALL] = 1;
    }

    // Slots 2..3 (Teammates) and 4..6 (Opponents)
    let mut tm_count = 0usize;
    let mut opp_count = 0usize;
    for (i, c) in cars.iter().enumerate() {
        if i == ego_idx {
            continue;
        }
        if c.team == ego_team {
            if tm_count < MAX_TEAMMATES {
                let slot = SLOT_TEAMMATES_START + tm_count;
                write_car_token(
                    &mut out_entities[slot * ENTITY_DIM..(slot + 1) * ENTITY_DIM],
                    c,
                    ego_pos,
                    ego_fwd,
                    ego_right,
                    ego_up,
                    false,
                    flip_xy,
                );
                out_mask[slot] = 1;
                tm_count += 1;
            }
        } else if opp_count < MAX_OPPONENTS {
            let slot = SLOT_OPPONENTS_START + opp_count;
            write_car_token(
                &mut out_entities[slot * ENTITY_DIM..(slot + 1) * ENTITY_DIM],
                c,
                ego_pos,
                ego_fwd,
                ego_right,
                ego_up,
                false,
                flip_xy,
            );
            out_mask[slot] = 1;
            opp_count += 1;
        }
    }

    // Slot 7: Global / Ego mechanics context token
    {
        let dst = &mut out_entities[SLOT_CONTEXT * ENTITY_DIM..(SLOT_CONTEXT + 1) * ENTITY_DIM];
        let ego_to_opp_loc = opp_goal
            .sub(ego_pos)
            .to_ego_local(ego_fwd, ego_right, ego_up);
        let ego_to_own_loc = own_goal
            .sub(ego_pos)
            .to_ego_local(ego_fwd, ego_right, ego_up);

        dst[0] = ego_to_opp_loc.x * INV_BACK_WALL_Y;
        dst[1] = ego_to_opp_loc.y * INV_BACK_WALL_Y;
        dst[2] = ego_to_opp_loc.z * INV_CEILING_Z;

        dst[3] = ego_to_own_loc.x * INV_BACK_WALL_Y;
        dst[4] = ego_to_own_loc.y * INV_BACK_WALL_Y;
        dst[5] = ego_to_own_loc.z * INV_CEILING_Z;

        dst[6] = (tm_count as f32) * 0.5;
        dst[7] = (opp_count as f32) / 3.0;
        dst[8] = if ego.has_jumped { 1.0 } else { 0.0 };
        dst[9] = if ego.has_double_jumped { 1.0 } else { 0.0 };
        dst[10] = if ego.has_flipped { 1.0 } else { 0.0 };
        dst[11] = if ego.is_jumping { 1.0 } else { 0.0 };
        dst[12] = if ego.is_flipping { 1.0 } else { 0.0 };
        dst[13] = if ego.is_auto_flipping { 1.0 } else { 0.0 };
        dst[14] = ego.jump_time / 0.2;
        dst[15] = ego.flip_time / 0.65;
        dst[16] = ego.air_time_since_jump / 1.5;
        dst[17] = ego.handbrake_val;
        dst[18] = ego.last_throttle;
        dst[19] = ego.last_steer;
        dst[20] = ego.last_pitch;
        dst[21] = ego.last_yaw;
        dst[22] = ego.last_roll;
        dst[23] = if ego.last_boost { 1.0 } else { 0.0 };
        dst[24] = if ego.last_jump { 1.0 } else { 0.0 };
        dst[25] = if ego.last_handbrake { 1.0 } else { 0.0 };
        out_mask[SLOT_CONTEXT] = 1;
    }

    // Slots 8..41: 34 Boost pads (canonical order relative to ego's attacking direction)
    for k in 0..NUM_BOOST_PADS {
        let phys_idx = if flip_xy { pad_sym.swap_teams[k] } else { k };
        let pad_pos = vec3f_from_pod(pad_sym.positions[phys_idx]).canon_xy(flip_xy);
        let pad_rel = pad_pos.sub(ego_pos);
        let pad_to_ball = ball_pos.sub(pad_pos);
        let ps = pad_states_canon[phys_idx];

        let slot = SLOT_PADS_START + k;
        let dst = &mut out_entities[slot * ENTITY_DIM..(slot + 1) * ENTITY_DIM];
        dst[0] = pad_pos.x * INV_SIDE_WALL_X;
        dst[1] = pad_pos.y * INV_BACK_WALL_Y;
        dst[2] = pad_pos.z * INV_CEILING_Z;

        let pad_loc = pad_rel.to_ego_local(ego_fwd, ego_right, ego_up);
        dst[3] = pad_loc.x * INV_SIDE_WALL_X;
        dst[4] = pad_loc.y * INV_SIDE_WALL_X;
        dst[5] = pad_loc.z * INV_CEILING_Z;

        dst[6] = if pad_sym.is_big[phys_idx] != 0 {
            1.0
        } else {
            0.0
        };
        dst[7] = if ps.is_active { 1.0 } else { 0.0 };
        dst[8] = ps.cooldown * 0.1;
        dst[9] = pad_rel.length() * INV_FIELD_DIAG;
        dst[10] = pad_to_ball.length() * INV_FIELD_DIAG;
        out_mask[slot] = 1;
    }
}

/// Build `[42, 26]` float32 entities + `[42]` uint8 mask for `ego_idx` from live RocketSim v3 states.
/// Note: `pad_states_canon` MUST already be ordered in canonical `[0..6 big, 6..34 small]` order.
#[allow(clippy::too_many_arguments)]
pub fn build_entity_obs_for_player(
    ego_idx: usize,
    num_players: usize,
    car_states: &[&CarState],
    car_teams: &[Team],
    car_actually_jumped: &[bool],
    car_jump_times: &[f32],
    car_flip_times: &[f32],
    ball_state: &BallState,
    pad_states_canon: &[PadObsView; NUM_BOOST_PADS],
    pad_sym: &BoostPadSymmetry,
    out_entities: &mut [f32],
    out_mask: &mut [u8],
) {
    let mut views = [CarObsView::default(); MAX_CARS];
    for i in 0..num_players {
        let cs = car_states[i];
        let lc = cs.prev_controls();
        let on_ground = cs.is_on_ground();
        let actually_jumped = car_actually_jumped[i];
        views[i] = CarObsView {
            team: car_teams[i],
            pos: Vec3f {
                x: cs.phys.pos.x,
                y: cs.phys.pos.y,
                z: cs.phys.pos.z,
            },
            vel: Vec3f {
                x: cs.phys.vel.x,
                y: cs.phys.vel.y,
                z: cs.phys.vel.z,
            },
            ang_vel: Vec3f {
                x: cs.phys.ang_vel.x,
                y: cs.phys.ang_vel.y,
                z: cs.phys.ang_vel.z,
            },
            forward: Vec3f {
                x: cs.phys.rot_mat.x_axis.x,
                y: cs.phys.rot_mat.x_axis.y,
                z: cs.phys.rot_mat.x_axis.z,
            },
            right: Vec3f {
                x: cs.phys.rot_mat.y_axis.x,
                y: cs.phys.rot_mat.y_axis.y,
                z: cs.phys.rot_mat.y_axis.z,
            },
            up: Vec3f {
                x: cs.phys.rot_mat.z_axis.x,
                y: cs.phys.rot_mat.z_axis.y,
                z: cs.phys.rot_mat.z_axis.z,
            },
            boost: cs.boost,
            is_on_ground: on_ground,
            has_flip_or_jump: cs.has_flip_or_jump(),
            is_demoed: cs.is_demoed,
            demo_respawn_timer: cs.demo_respawn_timer,
            is_supersonic: cs.is_supersonic,
            has_jumped: actually_jumped,
            has_double_jumped: if on_ground { false } else { cs.has_double_jumped },
            has_flipped: if on_ground { false } else { cs.has_flipped },
            is_jumping: cs.is_jumping,
            is_flipping: if on_ground { false } else { cs.is_flipping },
            is_auto_flipping: cs.is_auto_flipping,
            jump_time: car_jump_times[i],
            flip_time: car_flip_times[i],
            air_time_since_jump: if on_ground || !actually_jumped {
                0.0
            } else {
                cs.air_time_since_jump
            },
            handbrake_val: cs.handbrake_val,
            last_throttle: lc.throttle,
            last_steer: lc.steer,
            last_pitch: lc.pitch,
            last_yaw: lc.yaw,
            last_roll: lc.roll,
            last_boost: lc.boost,
            last_jump: lc.jump,
            last_handbrake: lc.handbrake,
        };
    }

    build_entity_obs_with_views(
        ego_idx,
        &views[..num_players],
        Vec3f {
            x: ball_state.phys.pos.x,
            y: ball_state.phys.pos.y,
            z: ball_state.phys.pos.z,
        },
        Vec3f {
            x: ball_state.phys.vel.x,
            y: ball_state.phys.vel.y,
            z: ball_state.phys.vel.z,
        },
        Vec3f {
            x: ball_state.phys.ang_vel.x,
            y: ball_state.phys.ang_vel.y,
            z: ball_state.phys.ang_vel.z,
        },
        pad_states_canon,
        pad_sym,
        out_entities,
        out_mask,
    );
}

/// Build `[42, 26]` float32 entities + `[42]` uint8 mask directly from an `ArenaSnapshot`.
pub fn build_entity_obs_from_snapshot(
    snap: &ArenaSnapshot,
    ego_idx: usize,
    pad_sym: &BoostPadSymmetry,
    out_entities: &mut [f32],
    out_mask: &mut [u8],
) {
    let n_players = (usize::from(snap.num_blue) + usize::from(snap.num_orange)).min(MAX_CARS);
    let mut views = [CarObsView::default(); MAX_CARS];
    for i in 0..n_players {
        let src = &snap.cars[i];
        let has_flip_or_jump = (src.is_on_ground != 0)
            || (src.has_jumped == 0)
            || ((src.has_double_jumped == 0)
                && (src.has_flipped == 0)
                && src.air_time_since_jump < 1.25);
        views[i] = CarObsView {
            team: if src.team == 0 {
                Team::Blue
            } else {
                Team::Orange
            },
            pos: vec3f_from_pod(src.pos),
            vel: vec3f_from_pod(src.vel),
            ang_vel: vec3f_from_pod(src.ang_vel),
            forward: vec3f_from_pod(src.rot_mat.forward),
            right: vec3f_from_pod(src.rot_mat.right),
            up: vec3f_from_pod(src.rot_mat.up),
            boost: src.boost,
            is_on_ground: src.is_on_ground != 0,
            has_flip_or_jump,
            is_demoed: src.is_demoed != 0,
            demo_respawn_timer: src.demo_respawn_timer,
            is_supersonic: src.is_supersonic != 0,
            has_jumped: src.has_jumped != 0,
            has_double_jumped: src.has_double_jumped != 0,
            has_flipped: src.has_flipped != 0,
            is_jumping: src.is_jumping != 0,
            is_flipping: src.is_flipping != 0,
            is_auto_flipping: src.is_auto_flipping != 0,
            jump_time: src.jump_time,
            flip_time: src.flip_time,
            air_time_since_jump: src.air_time_since_jump,
            handbrake_val: src.handbrake_val,
            last_throttle: src.last_controls.throttle,
            last_steer: src.last_controls.steer,
            last_pitch: src.last_controls.pitch,
            last_yaw: src.last_controls.yaw,
            last_roll: src.last_controls.roll,
            last_boost: src.last_controls.boost != 0,
            last_jump: src.last_controls.jump != 0,
            last_handbrake: src.last_controls.handbrake != 0,
        };
    }

    let pad_views: [PadObsView; NUM_BOOST_PADS] = std::array::from_fn(|k| PadObsView {
        is_active: snap.boost_pads[k].is_active != 0,
        cooldown: snap.boost_pads[k].cooldown,
    });

    build_entity_obs_with_views(
        ego_idx,
        &views[..n_players],
        vec3f_from_pod(snap.ball.pos),
        vec3f_from_pod(snap.ball.vel),
        vec3f_from_pod(snap.ball.ang_vel),
        &pad_views,
        pad_sym,
        out_entities,
        out_mask,
    );
}
