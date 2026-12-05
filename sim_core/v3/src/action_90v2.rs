use std::sync::OnceLock;

use rocketsim::{CarControls, CarState, consts};

use crate::snapshot::rotmat_to_euler;

pub const NUM_ACTIONS_90V2: usize = 90;
pub const NUM_GROUND_ACTIONS_90V2: usize = 24;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ActionTuple {
    pub throttle: f32,
    pub steer: f32,
    pub pitch: f32,
    pub yaw: f32,
    pub roll: f32,
    pub jump: f32,
    pub boost: f32,
    pub handbrake: f32,
}

impl ActionTuple {
    #[inline]
    pub const fn to_controls(self) -> CarControls {
        CarControls {
            throttle: self.throttle,
            steer: self.steer,
            pitch: self.pitch,
            yaw: self.yaw,
            roll: self.roll,
            jump: self.jump != 0.0,
            boost: self.boost != 0.0,
            handbrake: self.handbrake != 0.0,
        }
    }
}

pub struct Action90V2 {
    actions: [ActionTuple; NUM_ACTIONS_90V2],
    ground_mask: [u8; NUM_ACTIONS_90V2],
    air_mask: [u8; NUM_ACTIONS_90V2],
    jump_mask: [u8; NUM_ACTIONS_90V2],
    boost_mask: [u8; NUM_ACTIONS_90V2],
    mirror_table: [usize; NUM_ACTIONS_90V2],
}

impl Action90V2 {
    pub fn instance() -> &'static Self {
        static INSTANCE: OnceLock<Action90V2> = OnceLock::new();
        INSTANCE.get_or_init(Self::build)
    }

    fn build() -> Self {
        const BOOL_VALS: [f32; 2] = [0.0, 1.0];
        const TRI_VALS: [f32; 3] = [-1.0, 0.0, 1.0];

        let mut actions = [ActionTuple {
            throttle: 0.0,
            steer: 0.0,
            pitch: 0.0,
            yaw: 0.0,
            roll: 0.0,
            jump: 0.0,
            boost: 0.0,
            handbrake: 0.0,
        }; NUM_ACTIONS_90V2];
        let mut idx = 0usize;

        // Ground actions (24)
        for &throttle in &TRI_VALS {
            for &steer in &TRI_VALS {
                for &boost in &BOOL_VALS {
                    for &handbrake in &BOOL_VALS {
                        if boost == 1.0 && throttle != 1.0 {
                            continue;
                        }
                        actions[idx] = ActionTuple {
                            throttle,
                            steer,
                            pitch: 0.0,
                            yaw: steer,
                            roll: 0.0,
                            jump: 0.0,
                            boost,
                            handbrake,
                        };
                        idx += 1;
                    }
                }
            }
        }
        assert_eq!(idx, NUM_GROUND_ACTIONS_90V2);

        // Aerial actions (66)
        for &pitch in &TRI_VALS {
            for &yaw in &TRI_VALS {
                for &roll in &TRI_VALS {
                    for &jump in &BOOL_VALS {
                        for &boost in &BOOL_VALS {
                            if jump == 1.0 && yaw != 0.0 {
                                continue;
                            }
                            if pitch == 0.0 && roll == 0.0 && jump == 0.0 {
                                continue;
                            }
                            let handbrake =
                                if jump == 1.0 && (pitch != 0.0 || yaw != 0.0 || roll != 0.0) {
                                    1.0
                                } else {
                                    0.0
                                };
                            actions[idx] = ActionTuple {
                                throttle: boost,
                                steer: yaw,
                                pitch,
                                yaw,
                                roll,
                                jump,
                                boost,
                                handbrake,
                            };
                            idx += 1;
                        }
                    }
                }
            }
        }
        assert_eq!(idx, NUM_ACTIONS_90V2);

        let mut ground_mask = [0u8; NUM_ACTIONS_90V2];
        let mut air_mask = [0u8; NUM_ACTIONS_90V2];
        let mut jump_mask = [0u8; NUM_ACTIONS_90V2];
        let mut boost_mask = [0u8; NUM_ACTIONS_90V2];

        for i in 0..NUM_ACTIONS_90V2 {
            let a = actions[i];
            jump_mask[i] = u8::from(a.jump != 0.0);
            boost_mask[i] = u8::from(a.boost != 0.0);
            ground_mask[i] = u8::from(i < NUM_GROUND_ACTIONS_90V2);
            air_mask[i] = if i >= NUM_GROUND_ACTIONS_90V2 {
                u8::from(a.jump == 0.0)
            } else {
                // DefaultAction90V2 fix: restore the 6 pitch=roll=jump=0 aerial actions
                // (non-handbrake, throttle == boost) from ground table: indices {6, 8, 10, 14, 18, 22}.
                u8::from(a.throttle == a.boost && a.handbrake == 0.0)
            };
        }

        let mut mirror_table = [0usize; NUM_ACTIONS_90V2];
        for i in 0..NUM_ACTIONS_90V2 {
            let mut target = actions[i];
            target.steer = -target.steer;
            target.yaw = -target.yaw;
            target.roll = -target.roll;
            mirror_table[i] = (0..NUM_ACTIONS_90V2)
                .find(|&j| actions[j] == target)
                .expect("Action90V2: missing mirrored action entry");
        }

        Self {
            actions,
            ground_mask,
            air_mask,
            jump_mask,
            boost_mask,
            mirror_table,
        }
    }

    #[inline]
    pub fn to_controls(&self, index: usize) -> CarControls {
        self.actions[index].to_controls()
    }

    #[inline]
    pub fn mirror_index(&self, index: usize) -> usize {
        self.mirror_table[index]
    }

    #[inline]
    pub fn write_action_mask(&self, car: &CarState, out_mask90: &mut [u8]) {
        debug_assert_eq!(out_mask90.len(), NUM_ACTIONS_90V2);
        let base = if car.is_on_ground() {
            &self.ground_mask
        } else {
            &self.air_mask
        };
        let no_boost = car.boost <= 0.0;

        let auto_flip_eligible = if let Some(wn) = car.world_contact_normal() {
            let (_, _, roll) = rotmat_to_euler(car.phys.rot_mat);
            wn.z > std::f32::consts::FRAC_1_SQRT_2
                && roll.abs() > consts::car::autoflip::ROLL_THRESH
        } else {
            false
        };
        let allow_jump = car.has_flip_or_jump() || auto_flip_eligible;

        for i in 0..NUM_ACTIONS_90V2 {
            let mut m = base[i];
            if no_boost && self.boost_mask[i] != 0 {
                m = 0;
            }
            if allow_jump && self.jump_mask[i] != 0 {
                m = 1;
            }
            out_mask90[i] = m;
        }
    }
}
