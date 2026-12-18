use crate::OperandConstraint::{self, *};
use crate::OperandKind::{self, *};
use crate::{
    run, Algorithm, Allocation, Block, Function, Inst, InstRange, MachineEnv, Operand, OperandPos,
    PReg, PRegSet, ProgPoint, RegClass, RegallocOptions, VReg,
};
use alloc::vec;
use alloc::vec::Vec;

#[test]
fn test_debug_locations1() {
    let mach_env = mach_env(10);
    let mut options = RegallocOptions::default();
    options.validate_ssa = true;
    options.algorithm = Algorithm::Fastalloc;
    let mut f = RealFunction::new(vec![BlockBuildInfo {
        insts: vec![
            /* 0. */ vec![op(Def, 0, FixedReg(p(0)))],
            /* 1. */
            vec![
                op(Def, 1, FixedReg(p(0))),
                op(Use, 0, FixedReg(p(0))),
                op(Use, 0, Reg),
            ],
            /* 2. */
            vec![
                op(Def, 2, FixedReg(p(8))),
                op(Use, 0, FixedReg(p(2))),
                op(Use, 1, FixedReg(p(0))),
            ],
            /* 3. */ vec![op(Def, 3, FixedReg(p(9))), op(Use, 0, FixedReg(p(9)))],
        ],
    }]);
    f.debug_value_labels = vec![
        (v(0), i(0), i(4), 32),
        (v(2), i(2), i(4), 70),
        (v(2), i(2), i(4), 71),
        (v(3), i(3), i(4), 34),
    ];
    let result = run(&f, &mach_env, &options).unwrap();
    assert_eq!(
        result.debug_locations,
        vec![
            (
                32,
                ProgPoint::after(i(0)),
                ProgPoint::after(i(3)),
                alloc(p(9))
            ),
            (
                34,
                ProgPoint::after(i(3)),
                ProgPoint::before(i(4)),
                alloc(p(9))
            ),
            (
                70,
                ProgPoint::after(i(2)),
                ProgPoint::before(i(3)),
                alloc(p(8))
            ),
            (
                71,
                ProgPoint::after(i(2)),
                ProgPoint::before(i(3)),
                alloc(p(8))
            ),
        ]
    );
}

#[test]
fn test_debug_locations2() {
    let mach_env = mach_env(2);
    let mut options = RegallocOptions::default();
    options.validate_ssa = true;
    options.algorithm = Algorithm::Fastalloc;
    let mut f = RealFunction::new(vec![BlockBuildInfo {
        insts: vec![
            /* 0. */ vec![op(Def, 2, FixedReg(p(0)))],
            /* 1. */ vec![op(Def, 0, FixedReg(p(0)))],
            /* 2. */ vec![op(Def, 1, FixedReg(p(1)))],
            /* 3. */ vec![op(Use, 0, FixedReg(p(0))), op(Use, 0, FixedReg(p(1)))],
            /* 4. */ vec![op(Use, 1, FixedReg(p(1)))],
        ],
    }]);
    f.debug_value_labels = vec![
        (v(0), i(1), i(4), 10),
        (v(1), i(0), i(1), 11),
        (v(1), i(2), i(3), 23),
    ];
    let result = run(&f, &mach_env, &options).unwrap();
    assert_eq!(result.debug_locations.len(), 2);
    assert_eq!(
        result.debug_locations[0],
        (
            10,
            ProgPoint::after(i(1)),
            ProgPoint::after(i(3)),
            alloc(p(0))
        )
    );
    assert_eq!(result.debug_locations[1].0, 23);
    assert_eq!(result.debug_locations[1].1, ProgPoint::after(i(2)));
    assert_eq!(result.debug_locations[1].2, ProgPoint::after(i(4)));
    assert!(matches!(result.debug_locations[1].3.as_stack(), Some(_)));
}

impl RealFunction {
    fn new(blocks: Vec<BlockBuildInfo>) -> Self {
        assert!(blocks.len() <= 2, "Just for testing purposes");
        let mut f = Self::default();
        let mut max_vreg_num_seen = 0;
        for block in blocks.iter() {
            f.blocks.push(RealBlock {
                params: vec![],
                preds: vec![],
                succs: vec![],
            });
            let start_inst_idx = f.insts.len();
            for inst in block.insts.iter() {
                f.insts.push(RealInst {
                    inst: Inst::new(f.insts.len()),
                    kind: RealInstKind::Normal,
                });
                let start_op_idx = f.operands.len();
                for op in inst.iter() {
                    max_vreg_num_seen = max_vreg_num_seen.max(op.vreg().vreg());
                    f.operands.push(*op);
                }
                f.operand_ranges.push((start_op_idx, f.operands.len()));
            }
            if !block.insts.is_empty() {
                f.insts.last_mut().unwrap().kind = RealInstKind::Ret;
            }
            f.inst_ranges.push((start_inst_idx, f.insts.len()));
        }
        f.num_vregs = max_vreg_num_seen + 1;
        f
    }
}

fn mach_env(no_of_regs: usize) -> MachineEnv {
    MachineEnv {
        preferred_regs_by_class: [
            (0..no_of_regs)
                .map(|no| PReg::new(no, RegClass::Int))
                .collect(),
            PRegSet::empty(),
            PRegSet::empty(),
        ],
        non_preferred_regs_by_class: [PRegSet::empty(); 3],
        scratch_by_class: [None, None, None],
        fixed_stack_slots: vec![],
    }
}

fn op(kind: OperandKind, vreg_num: usize, constraint: OperandConstraint) -> Operand {
    Operand::new(
        VReg::new(vreg_num, RegClass::Int),
        constraint,
        kind,
        match kind {
            Use => OperandPos::Early,
            Def => OperandPos::Late,
        },
    )
}

fn alloc(preg: PReg) -> Allocation {
    Allocation::reg(preg)
}

fn v(vreg_num: usize) -> VReg {
    VReg::new(vreg_num, RegClass::Int)
}

fn i(inst: usize) -> Inst {
    Inst::new(inst)
}

fn p(hw_enc: usize) -> PReg {
    PReg::new(hw_enc, RegClass::Int)
}

struct BlockBuildInfo {
    insts: Vec<Vec<Operand>>,
}

#[derive(Default)]
struct RealFunction {
    blocks: Vec<RealBlock>,
    insts: Vec<RealInst>,
    operands: Vec<Operand>,
    operand_ranges: Vec<(usize, usize)>,
    inst_ranges: Vec<(usize, usize)>,
    num_vregs: usize,
    debug_value_labels: Vec<(VReg, Inst, Inst, u32)>,
}

struct RealBlock {
    params: Vec<VReg>,
    preds: Vec<Block>,
    succs: Vec<Block>,
}

struct RealInst {
    inst: Inst,
    kind: RealInstKind,
}

impl RealInst {
    fn is_branch(&self) -> bool {
        match self.kind {
            RealInstKind::Branch(_) => true,
            _ => false,
        }
    }

    fn is_ret(&self) -> bool {
        match self.kind {
            RealInstKind::Ret => true,
            _ => false,
        }
    }
}

enum RealInstKind {
    Normal,
    Branch(Vec<Vec<VReg>>),
    Ret,
}

impl Function for RealFunction {
    fn num_insts(&self) -> usize {
        self.insts.len()
    }

    fn num_blocks(&self) -> usize {
        self.blocks.len()
    }

    fn block_insns(&self, block: crate::Block) -> crate::InstRange {
        let (start, end) = self.inst_ranges[block.index()];
        if start != end {
            InstRange::new(
                self.insts[start].inst,
                Inst::new(self.insts[end - 1].inst.index() + 1),
            )
        } else {
            InstRange::new(Inst::new(0), Inst::new(0))
        }
    }

    fn allow_multiple_vreg_defs(&self) -> bool {
        false
    }

    fn block_params(&self, block: crate::Block) -> &[VReg] {
        &self.blocks[block.index()].params
    }

    fn block_preds(&self, block: crate::Block) -> &[crate::Block] {
        &self.blocks[block.index()].preds
    }

    fn block_succs(&self, block: Block) -> &[Block] {
        &self.blocks[block.index()].succs
    }

    fn debug_value_labels(&self) -> &[(VReg, Inst, Inst, u32)] {
        &self.debug_value_labels
    }

    fn entry_block(&self) -> Block {
        Block::new(0)
    }

    fn inst_clobbers(&self, _insn: Inst) -> crate::PRegSet {
        PRegSet::empty()
    }

    fn inst_operands(&self, insn: Inst) -> &[Operand] {
        let (start, end) = self.operand_ranges[insn.index()];
        &self.operands[start..end]
    }

    fn is_branch(&self, insn: Inst) -> bool {
        self.insts[insn.index()].is_branch()
    }

    fn is_ret(&self, insn: Inst) -> bool {
        self.insts[insn.index()].is_ret()
    }

    fn multi_spillslot_named_by_last_slot(&self) -> bool {
        false
    }

    fn num_vregs(&self) -> usize {
        self.num_vregs
    }

    fn spillslot_size(&self, regclass: crate::RegClass) -> usize {
        match regclass {
            RegClass::Int => 2,
            RegClass::Float => 4,
            RegClass::Vector => 8,
        }
    }

    fn branch_blockparams(&self, _block: Block, insn: Inst, succ_idx: usize) -> &[VReg] {
        match &self.insts[insn.index()].kind {
            RealInstKind::Branch(args) => &args[succ_idx],
            _ => &[],
        }
    }
}

#[cfg(feature = "checker")]
mod branch_def_tests {
    use super::*;
    use crate::checker::Checker;

    fn run_and_check(f: &RealFunction, env: &MachineEnv) -> crate::Output {
        let mut options = RegallocOptions::default();
        options.validate_ssa = true;
        options.algorithm = Algorithm::Fastalloc;
        let out = run(f, env, &options).expect("fastalloc failed");
        for block in 0..f.num_blocks() {
            let last = f.block_insns(Block::new(block)).last();
            if f.is_branch(last) {
                assert!(
                    !out.edits
                        .iter()
                        .any(|&(pos, _)| pos == ProgPoint::after(last)),
                    "unexpected edit after terminator branch {last:?}: {:?}",
                    out.edits
                );
            }
        }
        let mut checker = Checker::new(f, env);
        checker.prepare(&out);
        checker.run().expect("checker failed");
        out
    }

    fn build_cfg(
        num_vregs: usize,
        blocks: Vec<(
            Vec<VReg>,
            Vec<Block>,
            Vec<Block>,
            Vec<(Vec<Operand>, RealInstKind)>,
        )>,
    ) -> RealFunction {
        let mut f = RealFunction::default();
        f.num_vregs = num_vregs;
        for (params, preds, succs, insts) in blocks {
            f.blocks.push(RealBlock {
                params,
                preds,
                succs,
            });
            let start_inst = f.insts.len();
            for (ops, kind) in insts {
                let inst_ix = Inst::new(f.insts.len());
                f.insts.push(RealInst {
                    inst: inst_ix,
                    kind,
                });
                let start_op = f.operands.len();
                f.operands.extend(ops);
                f.operand_ranges.push((start_op, f.operands.len()));
            }
            f.inst_ranges.push((start_inst, f.insts.len()));
        }
        f
    }

    #[test]
    fn test_branch_def_any_duplicate_blockparams_first_dead() {
        // Reproduces wasmtime#15362: a branch instruction defines v0 with `Any`
        // and passes `[v0, v0]` to `block1(v1, v2)` where `v1` is unused and `v2` is live.
        let env = mach_env(4);
        let f = build_cfg(
            3,
            vec![
                (
                    vec![],
                    vec![],
                    vec![Block::new(1)],
                    vec![(
                        vec![op(Def, 0, Any)],
                        RealInstKind::Branch(vec![vec![v(0), v(0)]]),
                    )],
                ),
                (
                    vec![v(1), v(2)],
                    vec![Block::new(0)],
                    vec![],
                    vec![(vec![op(Use, 2, FixedReg(p(0)))], RealInstKind::Ret)],
                ),
            ],
        );
        let out = run_and_check(&f, &env);
        // Dead v1 needs no spillslot; v0 shares v2's single spillslot (size 2).
        assert_eq!(out.num_spillslots, 2);
    }

    #[test]
    fn test_branch_def_any_duplicate_blockparams_both_live() {
        let env = mach_env(4);
        let f = build_cfg(
            3,
            vec![
                (
                    vec![],
                    vec![],
                    vec![Block::new(1)],
                    vec![(
                        vec![op(Def, 0, Any)],
                        RealInstKind::Branch(vec![vec![v(0), v(0)]]),
                    )],
                ),
                (
                    vec![v(1), v(2)],
                    vec![Block::new(0)],
                    vec![],
                    vec![(vec![op(Use, 1, Reg), op(Use, 2, Reg)], RealInstKind::Ret)],
                ),
            ],
        );
        run_and_check(&f, &env);
    }

    #[test]
    fn test_branch_def_stack_multi_succ_and_livein() {
        let env = mach_env(4);
        // block0 defines v0 (Stack) and v1 (Any), branches to block1(v0, v1) and block2(v0).
        // block1 jumps to block3 which uses both block1's param v2 and v0 directly as a livein.
        let f = build_cfg(
            5,
            vec![
                (
                    vec![],
                    vec![],
                    vec![Block::new(1), Block::new(2)],
                    vec![(
                        vec![op(Def, 0, Stack), op(Def, 1, Any)],
                        RealInstKind::Branch(vec![vec![v(0), v(1)], vec![v(0)]]),
                    )],
                ),
                (
                    vec![v(2), v(3)],
                    vec![Block::new(0)],
                    vec![Block::new(3)],
                    vec![(vec![op(Use, 3, Reg)], RealInstKind::Branch(vec![vec![]]))],
                ),
                (
                    vec![v(4)],
                    vec![Block::new(0)],
                    vec![],
                    vec![(vec![op(Use, 4, Reg)], RealInstKind::Ret)],
                ),
                (
                    vec![],
                    vec![Block::new(1)],
                    vec![],
                    vec![(vec![op(Use, 2, Reg), op(Use, 0, Reg)], RealInstKind::Ret)],
                ),
            ],
        );
        run_and_check(&f, &env);
    }

    #[test]
    fn test_branch_def_fixed_and_duplicate_any_single_reg_no_clobber() {
        // Only 1 allocatable register p0 and no dedicated scratch register.
        // block0 branch defines v0 in FixedReg(p0) and v1 in Any, passing [v0, v1, v1]
        // to block1(v2, v3, v4). FixedReg(p0) must be saved to v2's spillslot before p0
        // is borrowed as scratch to copy v1's spillslot into v4's spillslot.
        let env = mach_env(1);
        let f = build_cfg(
            6,
            vec![
                (
                    vec![],
                    vec![],
                    vec![Block::new(1)],
                    vec![(
                        vec![op(Def, 0, FixedReg(p(0))), op(Def, 1, Any)],
                        RealInstKind::Branch(vec![vec![v(0), v(1), v(1)]]),
                    )],
                ),
                (
                    vec![v(2), v(3), v(4)],
                    vec![Block::new(0)],
                    vec![],
                    vec![
                        (vec![op(Use, 2, Reg)], RealInstKind::Normal),
                        (
                            vec![op(Def, 5, FixedReg(p(0))), op(Use, 3, Reg)],
                            RealInstKind::Normal,
                        ),
                        (vec![op(Use, 4, Reg)], RealInstKind::Ret),
                    ],
                ),
            ],
        );
        run_and_check(&f, &env);
    }

    #[test]
    fn test_branch_def_fixed_livein_no_post_branch_edit() {
        let env = mach_env(2);
        let f = build_cfg(
            1,
            vec![
                (
                    vec![],
                    vec![],
                    vec![Block::new(1), Block::new(2)],
                    vec![(
                        vec![op(Def, 0, FixedReg(p(0)))],
                        RealInstKind::Branch(vec![vec![], vec![]]),
                    )],
                ),
                (
                    vec![],
                    vec![Block::new(0)],
                    vec![],
                    vec![(vec![op(Use, 0, Reg)], RealInstKind::Ret)],
                ),
                (
                    vec![],
                    vec![Block::new(0)],
                    vec![],
                    vec![(vec![op(Use, 0, FixedReg(p(1)))], RealInstKind::Ret)],
                ),
            ],
        );
        run_and_check(&f, &env);
    }

    #[test]
    fn test_branch_def_fixed_stack_slot_with_live_fixed_reg() {
        let mut env = mach_env(2);
        env.fixed_stack_slots.push(p(32));
        let f = build_cfg(
            4,
            vec![
                (
                    vec![],
                    vec![],
                    vec![Block::new(1)],
                    vec![(
                        vec![op(Def, 0, FixedReg(p(1))), op(Def, 1, FixedReg(p(32)))],
                        RealInstKind::Branch(vec![vec![v(0), v(1)]]),
                    )],
                ),
                (
                    vec![v(2), v(3)],
                    vec![Block::new(0)],
                    vec![],
                    vec![(vec![op(Use, 2, Reg), op(Use, 3, Reg)], RealInstKind::Ret)],
                ),
            ],
        );
        run_and_check(&f, &env);
    }

    #[cfg(feature = "fuzzing")]
    #[test]
    fn fuzz_branch_defs() {
        arbtest::arbtest(|u| {
            let num_regs = u.int_in_range(1..=4)?;
            let mut env = mach_env(num_regs);
            if u.arbitrary()? {
                env.fixed_stack_slots.push(p(32));
            }
            let num_succs = u.int_in_range(1..=2)?;
            let num_defs = u.int_in_range(1..=5)?;
            let mut next_vreg = 0usize;
            let mut branch_ops = Vec::new();
            let mut used_fixed = Vec::new();
            let mut def_vregs = Vec::new();
            for _ in 0..num_defs {
                let vr = next_vreg;
                next_vreg += 1;
                def_vregs.push(v(vr));
                let choice = u.int_in_range(0..=2)?;
                let constraint = match choice {
                    0 => Any,
                    1 => Stack,
                    _ => {
                        let reg_ix = u.int_in_range(0..=num_regs)?;
                        let preg = if reg_ix == num_regs && !env.fixed_stack_slots.is_empty() {
                            p(32)
                        } else {
                            p(reg_ix % num_regs)
                        };
                        if used_fixed.contains(&preg) {
                            Any
                        } else {
                            used_fixed.push(preg);
                            FixedReg(preg)
                        }
                    }
                };
                branch_ops.push(op(Def, vr, constraint));
            }

            let mut branch_args = Vec::new();
            let mut succ_blocks = Vec::new();
            let mut blocks = Vec::new();
            for s in 0..num_succs {
                succ_blocks.push(Block::new(1 + s));
                let num_params = u.int_in_range(0..=5)?;
                let mut args = Vec::new();
                let mut params = Vec::new();
                for _ in 0..num_params {
                    args.push(*u.choose(&def_vregs)?);
                    let pv = v(next_vreg);
                    next_vreg += 1;
                    params.push(pv);
                }
                branch_args.push(args);

                let mut insts = Vec::new();
                let num_uses = u.int_in_range(0..=4)?;
                for ui in 0..num_uses {
                    let cand = if !params.is_empty() && u.arbitrary::<bool>()? {
                        *u.choose(&params)?
                    } else {
                        *u.choose(&def_vregs)?
                    };
                    let constraint = if u.arbitrary::<bool>()? { Reg } else { Any };
                    let kind = if ui + 1 == num_uses {
                        RealInstKind::Ret
                    } else {
                        RealInstKind::Normal
                    };
                    insts.push((vec![op(Use, cand.vreg(), constraint)], kind));
                }
                if insts.is_empty() {
                    insts.push((vec![], RealInstKind::Ret));
                }
                blocks.push((params, vec![Block::new(0)], vec![], insts));
            }

            let mut all_blocks = vec![(
                vec![],
                vec![],
                succ_blocks,
                vec![(branch_ops, RealInstKind::Branch(branch_args))],
            )];
            all_blocks.extend(blocks);
            let f = build_cfg(next_vreg, all_blocks);
            run_and_check(&f, &env);
            Ok(())
        })
        .budget_ms(1_000);
    }
}
