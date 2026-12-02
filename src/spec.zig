const std = @import("std");
const mdl = @import("model.zig");
const eng = @import("engine.zig");
const qc = @import("quant_cpu.zig");
const gguf = @import("gguf.zig");

/// DFlash 2 drafting and exact Leviathan speculative sampling.
pub const SpecEngine = struct {
    model: *mdl.Model,
    engine: *eng.Engine,
    io: std.Io,

    plain_ms: f64 = 24,
    block_timing: DraftTiming = .{},
    tree_timing: DraftTiming = .{},

    draft_depth: ?usize = null,
    draft_tree: bool = false,
    /// Adaptive DFlash 2 verify budget (EMA tracker selecting verify width M in {4, 6, 8}
    /// per stream: trims rejected tail tokens during high-entropy <think> while snapping
    /// immediately back to full M=8 during structured code generation).
    adaptive_verify: bool = true,
    ema_accepted: f32 = 4.5,
    ema_steps: u32 = 0,
    last_full_accept: bool = false,
    verify_width_counts: [eng.MAX_DECODE_M + 1]u64 = @splat(0),
    dflash_calls: u64 = 0,
    dflash_verify_rows: [8]u64 = @splat(0),
    dflash_ns: i96 = 0,
    verify_ns: i96 = 0,
    verify_calls: u64 = 0,
    tree_verify_calls: u64 = 0,
    total_drafted: u64 = 0,
    total_accepted: u64 = 0,

    const DraftTree = struct {
        tokens: [8]i32,
        depths: [8]u8,
        masks: [8]u8,
        parents: [8]u8,
        primary: [8]?u8,
        proposals: [8]eng.Top128Result,
    };

    const DraftTiming = struct {
        work_ms: f64 = 0,
        emitted: f64 = 0,
        samples: u32 = 0,
        plain_steps: u8 = 0,

        fn tryDraft(self: *DraftTiming) bool {
            if (self.plain_steps == 0) return true;
            self.plain_steps -= 1;
            return false;
        }

        fn observe(self: *DraftTiming, elapsed: f64, tokens: usize, plain_ms: f64, probe_after: u8) void {
            const weight: f64 = if (self.samples == 0) 1.0 else 0.25;
            self.samples +|= 1;
            self.work_ms += weight * (elapsed - self.work_ms);
            self.emitted += weight * (@as(f64, @floatFromInt(tokens)) - self.emitted);
            if (self.samples >= 4 and self.work_ms > 1.02 * plain_ms * self.emitted) self.plain_steps = probe_after;
        }
    };

    pub fn init(io: std.Io, model: *mdl.Model, engine: *eng.Engine) SpecEngine {
        return .{ .model = model, .engine = engine, .io = io };
    }

    pub fn resetStats(self: *SpecEngine) void {
        self.plain_ms = 24;
        self.block_timing = .{};
        self.tree_timing = .{};
        self.ema_accepted = 4.5;
        self.ema_steps = 0;
        self.last_full_accept = false;
        self.verify_width_counts = @splat(0);
        self.dflash_calls = 0;
        self.dflash_verify_rows = @splat(0);
        self.dflash_ns = 0;
        self.verify_ns = 0;
        self.verify_calls = 0;
        self.tree_verify_calls = 0;
        self.total_drafted = 0;
        self.total_accepted = 0;
    }

    /// Select the per-step DFlash 2 draft chain length k_max (verify width M = 1 + k_max):
    ///   - M = 8 (k_max = 7) when optimistic, full-accept burst, or EMA accepted >= 3.5 (code/JSON)
    ///   - M = 6 (k_max = 5) when 1.8 <= EMA accepted < 3.5 (medium-entropy prose)
    ///   - M = 4 (k_max = 3) when EMA accepted < 1.8 (high-entropy <think> planning)
    pub fn selectDraftChainLimit(self: *const SpecEngine) usize {
        if (self.draft_depth) |d| return d;
        if (!self.adaptive_verify) return mdl.DFLASH_BLOCK - 1;
        if (self.ema_steps < 2 or self.last_full_accept or self.ema_accepted >= 3.5) return 7; // M=8
        if (self.ema_accepted >= 1.8) return 5; // M=6
        return 3; // M=4
    }

    pub fn observeAcceptance(self: *SpecEngine, k_got: usize, accepted: usize) void {
        const full = accepted == k_got and k_got > 0;
        self.last_full_accept = full;
        const alpha: f32 = if (self.ema_steps == 0) 0.5 else 0.25;
        self.ema_accepted = (1.0 - alpha) * self.ema_accepted + alpha * @as(f32, @floatFromInt(accepted));
        // Snap immediately back up to M=8 on a full-block accept (e.g. <think> -> code transition).
        if (full and k_got < mdl.DFLASH_BLOCK - 1) {
            self.ema_accepted = @max(self.ema_accepted, 4.0);
        }
        self.ema_steps +|= 1;
        const m = 1 + k_got;
        if (m < self.verify_width_counts.len) self.verify_width_counts[m] += 1;
    }

    fn selectorRow(book: []const u8, token: i32, out: *[mdl.DFLASH_RANK]f32, t: gguf.GgmlType, row_bytes: usize) void {
        qc.dequantRowScalar(t, book[@as(usize, @intCast(token)) * row_bytes ..][0..row_bytes], out);
    }

    fn dflashProposal(
        weights: *const mdl.DflashWeights,
        predecessor: i32,
        gate: *const [mdl.DFLASH_RANK]f32,
        candidates: *const [mdl.DFLASH_TOPK]i32,
        unary: *const [mdl.DFLASH_TOPK]f32,
    ) eng.Top128Result {
        var cond: [mdl.DFLASH_RANK]f32 = undefined;
        selectorRow(weights.predecessor, predecessor, &cond, weights.predecessor_type, weights.predecessor_row_bytes);
        for (&cond, gate) |*v, g| v.* *= g;
        var top: eng.Top128Result = .{};
        @memset(&top.val, -std.math.inf(f32));
        for (candidates, unary, 0..) |candidate, base, i| {
            var next: [mdl.DFLASH_RANK]f32 = undefined;
            selectorRow(weights.successor, candidate, &next, weights.successor_type, weights.successor_row_bytes);
            const Vec = @Vector(mdl.DFLASH_RANK, f32);
            const correction = @reduce(.Add, @as(Vec, cond) * @as(Vec, next));
            const logit = mdl.SOFTCAP * std.math.tanh((base + correction) / mdl.SOFTCAP);
            var j = i;
            while (j > 0 and logit > top.val[j - 1]) : (j -= 1) {
                top.val[j] = top.val[j - 1];
                top.idx[j] = top.idx[j - 1];
            }
            top.val[j] = logit;
            top.idx[j] = candidate;
        }
        return top;
    }

    fn dflashRow(self: *const SpecEngine, predecessor: i32, row: usize) eng.Top128Result {
        return dflashProposal(
            &self.model.dflash.?,
            predecessor,
            self.engine.h_mlp_in[row * mdl.DFLASH_RANK ..][0..mdl.DFLASH_RANK],
            self.engine.h_top_idx[row * 128 ..][0..mdl.DFLASH_TOPK],
            self.engine.h_top_val[row * 128 ..][0..mdl.DFLASH_TOPK],
        );
    }

    fn makeTree(self: *const SpecEngine, anchor: i32, root: eng.Top128Result, temp: f32, rng: *std.Random.DefaultPrng) DraftTree {
        const first = sampleWithProb(&root, temp, 1, 0, rng).tok;
        const second = if (first != root.idx[0]) root.idx[0] else root.idx[1];
        var tree: DraftTree = .{
            .tokens = undefined,
            .depths = undefined,
            .masks = undefined,
            .parents = .{ 0, 0, 0, 1, 1, 2, 3, 5 },
            .primary = @splat(null),
            .proposals = undefined,
        };
        tree.tokens[0] = anchor;
        tree.depths[0] = 0;
        tree.masks[0] = 1;
        tree.proposals[0] = root;
        tree.primary[0] = 1;
        tree.tokens[1] = first;
        tree.tokens[2] = second;
        for (1..tree.tokens.len) |row| {
            const parent = tree.parents[row];
            const depth = tree.depths[parent] + 1;
            tree.depths[row] = depth;
            tree.masks[row] = tree.masks[parent] | (@as(u8, 1) << @as(u3, @intCast(row)));
            if (row <= 2) continue;
            if (tree.primary[parent]) |primary| {
                const top = tree.proposals[parent].idx;
                tree.tokens[row] = if (tree.tokens[primary] != top[0]) top[0] else top[1];
            } else {
                const proposal = self.dflashRow(tree.tokens[parent], depth - 1);
                tree.proposals[parent] = proposal;
                tree.primary[parent] = @intCast(row);
                tree.tokens[row] = sampleWithProb(&proposal, temp, 1, 0, rng).tok;
            }
        }
        return tree;
    }

    fn draftDflash(self: *SpecEngine, anchor: i32, pos: usize, draft: []i32, q_slots: []eng.Top128Result, temp: f32, rng: *std.Random.DefaultPrng, gate_verify: bool, tree: ?*?DraftTree) !usize {
        const start = std.Io.Clock.awake.now(self.io);
        try self.engine.runDflashBlock(anchor, pos);
        defer {
            self.dflash_calls += 1;
            self.dflash_ns += start.durationTo(std.Io.Clock.awake.now(self.io)).nanoseconds;
        }
        var predecessor = anchor;
        var confidence: f32 = 1;
        var count: usize = 0;
        for (draft, q_slots, 0..) |*token, *proposal, j| {
            proposal.* = self.dflashRow(predecessor, j);
            if (j == 0) if (tree) |dest| {
                var probs: [128]f32 = undefined;
                _ = top128Distribution(proposal, temp, 1, 0, &probs);
                if (probs[0] < 0.75) {
                    dest.* = self.makeTree(anchor, proposal.*, temp, rng);
                    return 0;
                }
            };
            const sampled = sampleWithProb(proposal, temp, 1, 0, rng);
            token.* = sampled.tok;
            predecessor = token.*;
            confidence *= sampled.p;
            count = j + 1;
            if (gate_verify and count % 2 == 1 and confidence < 0.22) break;
        }
        return count;
    }

    pub fn checkDflashBlock(self: *SpecEngine, anchor: i32, pos: usize) !void {
        const engine = self.engine;
        const saved = engine.torque_enabled;
        defer {
            engine.torque_enabled = saved;
            self.resetStats();
        }
        var eager: [mdl.DFLASH_BLOCK - 1]eng.Top128Result = undefined;
        var graph: [mdl.DFLASH_BLOCK - 1]eng.Top128Result = undefined;
        var draft: [mdl.DFLASH_BLOCK - 1]i32 = undefined;
        var rng = std.Random.DefaultPrng.init(42);
        engine.torque_enabled = false;
        _ = try self.draftDflash(anchor, pos, &draft, &eager, 0, &rng, false, null);
        engine.torque_enabled = true;
        _ = try self.draftDflash(anchor, pos, &draft, &graph, 0, &rng, false, null);
        for (eager, graph) |a, b| {
            if (!std.mem.eql(i32, &a.idx, &b.idx) or !std.mem.eql(f32, &a.val, &b.val))
                return error.DflashBlockMismatch;
            for (a.val[0..mdl.DFLASH_TOPK], a.idx[0..mdl.DFLASH_TOPK]) |v, i| {
                if (!std.math.isFinite(v) or i < 0 or i >= mdl.VOCAB_UNPAD) return error.InvalidDflashProposal;
            }
        }
        std.debug.print("[spec-check] DFlash 2 eight-row block matches between immediate execution and Torque\n", .{});
    }

    /// Exact target distribution over the GPU Top-128 shortlist.
    ///
    /// Truncates to `top_k` (`0` = all 128), computes Softmax(val / temp),
    /// truncates by nucleus (`top_p`), and renormalizes. Greedy decoding is
    /// represented as a point mass on the argmax so rejection sampling stays
    /// bit-identical when temp <= 0.
    fn top128Distribution(top: *const eng.Top128Result, temp: f32, top_p: f32, top_k: u32, probs: *[128]f32) usize {
        if (temp <= 1e-4) {
            @memset(probs, 0.0);
            probs[0] = 1.0;
            return 1;
        }
        const k_limit: usize = if (top_k > 0 and top_k < 128) @intCast(top_k) else 128;
        const max_v = top.val[0];
        var sum: f32 = 0.0;
        var count: usize = 0;
        for (0..k_limit) |i| {
            if (top.val[i] == -std.math.inf(f32)) break;
            const p = @exp((top.val[i] - max_v) / temp);
            probs[i] = p;
            sum += p;
            count += 1;
        }
        if (!(sum > 0.0) or !std.math.isFinite(sum)) {
            @memset(probs, 0.0);
            probs[0] = 1.0;
            return 1;
        }
        var cum: f32 = 0.0;
        var cut: usize = count;
        for (0..count) |i| {
            probs[i] /= sum;
            cum += probs[i];
            if (top_p < 1 and cum >= top_p) {
                cut = i + 1;
                break;
            }
        }
        var kept: f32 = 0.0;
        for (0..cut) |i| kept += probs[i];
        if (kept > 0.0) {
            for (0..cut) |i| probs[i] /= kept;
        }
        return cut;
    }

    /// Keep the intersection of the 0.80 nucleus and the 0.10 min-p set.
    /// Mask the logits once so sampling, acceptance and residuals all use
    /// the same renormalized proposal.
    fn truncateProposal(top: *eng.Top128Result, temp: f32) void {
        if (temp <= 1e-4) return;
        var probs: [128]f32 = undefined;
        var cut = top128Distribution(top, temp, 0.80, 0, &probs);
        const threshold = probs[0] * 0.10;
        while (cut > 1 and probs[cut - 1] < threshold) cut -= 1;
        @memset(top.val[cut..], -std.math.inf(f32));
    }

    /// Draw the bonus token from norm(max(0, p - q)) after a rejection.
    /// The FULL proposal distribution is required: for a deterministic draft
    /// q(draft)=1 zeroes the draft's mass; for a DFlash 2 draft the whole q
    /// shortlist is subtracted, which is what makes the sampler lossless.
    fn sampleTop128Residual(top: *const eng.Top128Result, q_top: *const eng.Top128Result, temp: f32, top_p: f32, top_k: u32, rng: *std.Random.DefaultPrng) i32 {
        var p: [128]f32 = undefined;
        const cut = top128Distribution(top, temp, top_p, top_k, &p);
        var q: [128]f32 = undefined;
        const q_cut = top128Distribution(q_top, temp, 1, 0, &q);
        var total: f32 = 0.0;
        for (0..cut) |i| {
            var w = p[i];
            for (0..q_cut) |j| {
                if (q_top.idx[j] == top.idx[i]) {
                    w = @max(0.0, w - q[j]);
                    break;
                }
            }
            p[i] = w;
            total += w;
        }
        if (!(total > 0.0)) return top.idx[0];
        var r = rng.random().float(f32) * total;
        for (0..cut) |i| {
            r -= p[i];
            if (r < 0.0) return top.idx[i];
        }
        return top.idx[0];
    }

    /// Probability the proposal assigns to `token` (q(draft) for acceptance).
    fn proposalProb(q_top: *const eng.Top128Result, temp: f32, top_p: f32, top_k: u32, token: i32, scratch: *[128]f32) f32 {
        const cut = top128Distribution(q_top, temp, top_p, top_k, scratch);
        for (0..cut) |i| {
            if (q_top.idx[i] == token) return scratch[i];
        }
        return 0.0;
    }

    /// Deterministic proposal q = delta(token), used for RAD-1 / greedy drafts.
    fn pointMass(token: i32) eng.Top128Result {
        var q: eng.Top128Result = .{ .val = @splat(-std.math.inf(f32)) };
        q.idx[0] = token;
        q.val[0] = 0.0;
        return q;
    }

    /// Leviathan acceptance probability min(1, p(d)/q(d)).
    fn acceptDraft(p_d: f32, q_d: f32, rng: *std.Random.DefaultPrng) bool {
        const ratio: f32 = if (q_d > 0.0) p_d / q_d else 0.0;
        return ratio >= 1.0 or rng.random().float(f32) < ratio;
    }

    /// Sample a token from GPU Top-128 candidates (exact greedy when temp <= 0, temperature + top_k + top_p otherwise).
    pub fn sampleTop128(top: *const eng.Top128Result, temp: f32, top_p: f32, top_k: u32, rng: *std.Random.DefaultPrng) i32 {
        return SpecEngine.sampleWithProb(top, temp, top_p, top_k, rng).tok;
    }

    pub const SamplingConstraints = struct {
        boundaries: []const i32 = &.{},
        excluded_token: ?i32 = null,

        pub fn filter(self: SamplingConstraints, top: *eng.Top128Result) void {
            const token = self.excluded_token orelse return;
            const row = std.mem.indexOfScalar(i32, &top.idx, token) orelse return;
            for (row..top.idx.len - 1) |i| {
                top.idx[i] = top.idx[i + 1];
                top.val[i] = top.val[i + 1];
            }
            top.idx[top.idx.len - 1] = -1;
            top.val[top.val.len - 1] = -std.math.inf(f32);
        }
    };

    /// Sample and return both the token and its exact proposal probability q(tok).
    fn sampleWithProb(top: *const eng.Top128Result, temp: f32, top_p: f32, top_k: u32, rng: *std.Random.DefaultPrng) struct { tok: i32, p: f32 } {
        var probs: [128]f32 = undefined;
        const cut = top128Distribution(top, temp, top_p, top_k, &probs);
        var r = rng.random().float(f32);
        for (0..cut) |i| {
            r -= probs[i];
            if (r < 0.0) return .{ .tok = top.idx[i], .p = probs[i] };
        }
        return .{ .tok = top.idx[0], .p = probs[0] };
    }

    fn verifyTree(self: *SpecEngine, tree: *const DraftTree, pos: usize, opts: eng.ForwardOpts, temp: f32, top_p: f32, top_k: u32, rng: *std.Random.DefaultPrng, constraints: SamplingConstraints, out: *[eng.MAX_DECODE_M]i32) !usize {
        var positions: [8]i32 = undefined;
        for (&positions, tree.depths) |*p, depth| p.* = @intCast(pos + depth);
        var top: [8]eng.Top128Result = undefined;
        var verify = opts;
        verify.compute_logits = true;
        verify.all_logits = true;
        verify.save_ring = true;
        verify.tree_masks = tree.masks;
        const started = std.Io.Clock.awake.now(self.io);
        try self.engine.forward(&tree.tokens, &positions, verify, &top);

        var path: [8]u8 = undefined;
        var parent: u8 = 0;
        var count: usize = 0;
        while (true) : (count += 1) {
            path[count] = parent;
            const p = &top[parent];
            constraints.filter(p);
            const token = if (tree.primary[parent]) |child| sample: {
                const proposal = &tree.proposals[parent];
                const draft = tree.tokens[child];
                var scratch: [128]f32 = undefined;
                const q_d = proposalProb(proposal, temp, 1, 0, draft, &scratch);
                var p_probs: [128]f32 = undefined;
                const p_cut = top128Distribution(p, temp, top_p, top_k, &p_probs);
                var p_d: f32 = 0.0;
                for (0..p_cut) |i| {
                    if (p.idx[i] == draft) {
                        p_d = p_probs[i];
                        break;
                    }
                }
                if (SpecEngine.acceptDraft(p_d, q_d, rng)) {
                    break :sample draft;
                }
                break :sample sampleTop128Residual(p, proposal, temp, top_p, top_k, rng);
            } else sampleTop128(p, temp, top_p, top_k, rng);
            out[count] = token;
            if (std.mem.indexOfScalar(i32, constraints.boundaries, token) != null) break;

            // The primary proposal and its residual together sample p exactly.
            // Sibling rows only supply already-verified state if that draw
            // lands on them. They do not reweight the residual distribution.
            const next: ?u8 = for (tree.parents[parent + 1 ..], parent + 1..) |ancestor, row| {
                if (ancestor == parent and tree.tokens[row] == token) break @as(u8, @intCast(row));
            } else null;
            parent = next orelse break;
        }
        try self.engine.commitTree(pos, path[0 .. count + 1]);
        self.verify_ns += started.durationTo(std.Io.Clock.awake.now(self.io)).nanoseconds;
        self.verify_calls += 1;
        self.tree_verify_calls += 1;
        self.dflash_verify_rows[7] += 1;
        self.total_drafted += 7;
        self.total_accepted += count;
        return count + 1;
    }

    /// Verify DFlash 2 proposals with exact Leviathan rejection sampling and roll back rejected rows.
    /// Emits through the first sampling boundary and leaves the final token
    /// pending so the caller can choose the temperature for its successor.
    pub fn stepSpeculative(
        self: *SpecEngine,
        last_tok: i32,
        cur_pos: usize,
        opts: eng.ForwardOpts,
        temp: f32,
        top_p: f32,
        top_k: u32,
        rng: *std.Random.DefaultPrng,
        limit: usize,
        constraints: SamplingConstraints,
        out_tokens: *[eng.MAX_DECODE_M]i32,
    ) !usize {
        const auto = self.draft_depth == null;
        const started = std.Io.Clock.awake.now(self.io);
        const max_chain = @min(self.selectDraftChainLimit(), limit -| 1);
        var timing: ?*DraftTiming = null;
        var draft: [eng.MAX_DECODE_M - 1]i32 = undefined;
        var q_slots: [eng.MAX_DECODE_M - 1]eng.Top128Result = undefined;
        const dflash_ready = opts.record_draft and self.engine.canDraftDflash(cur_pos);
        var k_got: usize = 0;
        if (max_chain > 0 and dflash_ready and (!auto or self.block_timing.tryDraft())) {
            timing = &self.block_timing;
            const block_chain = if (auto and max_chain % 2 == 0) max_chain - 1 else max_chain;
            var tree: ?DraftTree = null;
            const branch = self.draft_tree and auto and block_chain == 7 and temp > 1e-4 and self.tree_timing.tryDraft();
            k_got = try self.draftDflash(last_tok, cur_pos, draft[0..block_chain], q_slots[0..block_chain], temp, rng, auto, if (branch) &tree else null);
            if (tree) |*proposals| {
                const count = try self.verifyTree(proposals, cur_pos, opts, temp, top_p, top_k, rng, constraints, out_tokens);
                const ms = @as(f64, @floatFromInt(started.durationTo(std.Io.Clock.awake.now(self.io)).nanoseconds)) / 1e6;
                const linear_ms = if (self.block_timing.samples >= 4)
                    self.block_timing.work_ms / self.block_timing.emitted
                else
                    self.plain_ms;
                self.tree_timing.observe(ms, count, linear_ms, 6);
                return count;
            }
            self.dflash_verify_rows[k_got] += 1;
        }

        // Plain M=1 decode if no draft available
        if (k_got == 0) {
            var top: [1]eng.Top128Result = undefined;
            const tids = [1]i32{last_tok};
            const pss = [1]i32{@intCast(cur_pos)};
            var fopts = opts;
            fopts.compute_logits = true;
            fopts.all_logits = false;
            fopts.save_ring = false;
            fopts.record_draft = fopts.record_draft and self.draft_depth != 0;
            try self.engine.forward(&tids, &pss, fopts, &top);
            constraints.filter(&top[0]);
            out_tokens[0] = sampleTop128(&top[0], temp, top_p, top_k, rng);
            self.verify_width_counts[1] += 1;
            if (auto) {
                const elapsed = started.durationTo(std.Io.Clock.awake.now(self.io)).nanoseconds;
                self.plain_ms += 0.25 * (@as(f64, @floatFromInt(elapsed)) / 1e6 - self.plain_ms);
            }
            return 1;
        }

        // Verify [last_tok, draft[0..k_got-1]] in a single batched forward (M = 1 + k_got)!
        const M = 1 + k_got;
        var tids: [eng.MAX_DECODE_M]i32 = undefined;
        var pss: [eng.MAX_DECODE_M]i32 = undefined;
        tids[0] = last_tok;
        pss[0] = @intCast(cur_pos);
        for (0..k_got) |j| {
            tids[1 + j] = draft[j];
            pss[1 + j] = @intCast(cur_pos + 1 + j);
        }

        var tops: [eng.MAX_DECODE_M]eng.Top128Result = undefined;
        var vopts = opts;
        vopts.compute_logits = true;
        vopts.all_logits = true;
        vopts.save_ring = true;
        const verify_start = std.Io.Clock.awake.now(self.io);
        try self.engine.forward(tids[0..M], pss[0..M], vopts, tops[0..M]);
        self.verify_ns += verify_start.durationTo(std.Io.Clock.awake.now(self.io)).nanoseconds;
        self.verify_calls += 1;

        var accepted: usize = 0;
        var bonus_tok: i32 = 0;
        var accepted_boundary = false;
        var probs: [128]f32 = undefined;
        var q_probs: [128]f32 = undefined;
        while (accepted < k_got) : (accepted += 1) {
            constraints.filter(&tops[accepted]);
            const d = draft[accepted];
            const q_top = &q_slots[accepted];
            const q_d = SpecEngine.proposalProb(q_top, temp, 1, 0, d, &q_probs);
            const cut = top128Distribution(&tops[accepted], temp, top_p, top_k, &probs);
            var p_d: f32 = 0.0;
            for (0..cut) |i| {
                if (tops[accepted].idx[i] == d) {
                    p_d = probs[i];
                    break;
                }
            }
            if (SpecEngine.acceptDraft(p_d, q_d, rng)) {
                out_tokens[accepted] = d;
                if (std.mem.indexOfScalar(i32, constraints.boundaries, d) != null) {
                    accepted += 1;
                    accepted_boundary = true;
                    break;
                }
            } else {
                bonus_tok = SpecEngine.sampleTop128Residual(&tops[accepted], q_top, temp, top_p, top_k, rng);
                break;
            }
        }
        const emitted = accepted + @as(usize, @intFromBool(!accepted_boundary));
        if (accepted == k_got and !accepted_boundary) {
            constraints.filter(&tops[k_got]);
            bonus_tok = sampleTop128(&tops[k_got], temp, top_p, top_k, rng);
        } else {
            // Keep the last emitted token pending for the next decode step.
            try self.engine.rollbackShortConv(emitted - 1);
            self.engine.truncateDflashContext(cur_pos + emitted);
            self.engine.clampKvBounds(cur_pos + emitted);
            self.engine.cur_seq_len = cur_pos + emitted;
        }
        if (!accepted_boundary) out_tokens[accepted] = bonus_tok;

        self.observeAcceptance(k_got, accepted);
        if (auto) {
            if (timing) |stats| {
                const elapsed = started.durationTo(std.Io.Clock.awake.now(self.io)).nanoseconds;
                // Probe again after at most four plain steps. Transient low
                // acceptance does not switch DFlash off for the rest of a turn.
                stats.observe(@as(f64, @floatFromInt(elapsed)) / 1e6, emitted, self.plain_ms, 4);
            }
        }
        self.total_drafted += k_got;
        self.total_accepted += accepted;
        return emitted;
    }
};

fn makeTop(tokens: [3]i32, probs: [3]f32) eng.Top128Result {
    var top: eng.Top128Result = .{};
    for (0..3) |i| {
        top.idx[i] = tokens[i];
        top.val[i] = @log(probs[i]);
    }
    return top;
}

test "an excluded thinking opener cannot be sampled from target logits or the draft residual" {
    const opener = 10;
    var target = makeTop(.{ opener, 20, 30 }, .{ 0.9, 0.06, 0.04 });
    const constraints: SpecEngine.SamplingConstraints = .{ .excluded_token = opener };
    constraints.filter(&target);
    const proposal = SpecEngine.pointMass(opener);
    var rng = std.Random.DefaultPrng.init(42);
    var scratch: [128]f32 = undefined;
    try std.testing.expectEqual(@as(i32, 20), SpecEngine.sampleTop128(&target, 0, 1, 64, &rng));
    try std.testing.expectEqual(@as(f32, 0), SpecEngine.proposalProb(&target, 0.6, 1, 64, opener, &scratch));
    for (0..128) |_| {
        const token = SpecEngine.sampleTop128Residual(&target, &proposal, 0.6, 1, 64, &rng);
        try std.testing.expect(token == 20 or token == 30);
    }
}

test "top_k filtering truncates candidates before softmax and renormalization" {
    const target = makeTop(.{ 10, 20, 30 }, .{ 0.5, 0.3, 0.2 });
    var probs: [128]f32 = undefined;
    const cut = SpecEngine.top128Distribution(&target, 1.0, 1.0, 2, &probs);
    try std.testing.expectEqual(@as(usize, 2), cut);
    try std.testing.expectApproxEqAbs(@as(f32, 0.5 / 0.8), probs[0], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 0.3 / 0.8), probs[1], 1e-5);
}

test "speculative rejection sampling reproduces the target distribution (deterministic q=1)" {
    const target = makeTop(.{ 10, 20, 30 }, .{ 0.5, 0.3, 0.2 });
    const q_top = SpecEngine.pointMass(10); // greedy draft: q(draft)=1
    var scratch: [128]f32 = undefined;
    const q_d = SpecEngine.proposalProb(&q_top, 1.0, 1.0, 0, 10, &scratch);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), q_d, 1e-5);

    var rng = std.Random.DefaultPrng.init(1234);
    var counts = [3]usize{ 0, 0, 0 };
    const N: usize = 60000;
    for (0..N) |_| {
        const got = if (SpecEngine.acceptDraft(0.5, q_d, &rng))
            10
        else
            SpecEngine.sampleTop128Residual(&target, &q_top, 1.0, 1.0, 64, &rng);
        counts[
            switch (got) {
                10 => 0,
                20 => 1,
                30 => 2,
                else => unreachable,
            }
        ] += 1;
    }
    const want = [3]f32{ 0.5, 0.3, 0.2 };
    for (0..3) |i| {
        try std.testing.expectApproxEqAbs(want[i], @as(f32, @floatFromInt(counts[i])) / @as(f32, @floatFromInt(N)), 0.01);
    }
}

test "full and truncated proposals reproduce the target nucleus" {
    const target = makeTop(.{ 10, 20, 30 }, .{ 0.5, 0.3, 0.2 });
    const temp = 0.7;
    const top_p = 0.8;
    const w0 = std.math.pow(f32, 0.5, 1.0 / temp);
    const w1 = std.math.pow(f32, 0.3, 1.0 / temp);
    const want = [3]f32{ w0 / (w0 + w1), w1 / (w0 + w1), 0 };
    for ([_]bool{ false, true }) |truncated| {
        var q_top = makeTop(.{ 20, 30, 40 }, .{ 0.5, 0.3, 0.2 });
        var scratch: [128]f32 = undefined;
        if (truncated) {
            SpecEngine.truncateProposal(&q_top, temp);
            try std.testing.expectEqual(@as(f32, 0), SpecEngine.proposalProb(&q_top, temp, 1, 0, 40, &scratch));
        }
        var rng = std.Random.DefaultPrng.init(4321);
        var counts = [3]usize{ 0, 0, 0 };
        const N: usize = 60000;
        for (0..N) |_| {
            const draft = SpecEngine.sampleWithProb(&q_top, temp, 1, 0, &rng);
            const p_d = SpecEngine.proposalProb(&target, temp, top_p, 64, draft.tok, &scratch);
            const got = if (SpecEngine.acceptDraft(p_d, draft.p, &rng))
                draft.tok
            else
                SpecEngine.sampleTop128Residual(&target, &q_top, temp, top_p, 64, &rng);
            counts[
                switch (got) {
                    10 => 0,
                    20 => 1,
                    30 => 2,
                    else => unreachable,
                }
            ] += 1;
        }
        for (want, counts) |expected, count| {
            try std.testing.expectApproxEqAbs(expected, @as(f32, @floatFromInt(count)) / @as(f32, @floatFromInt(N)), 0.01);
        }
    }
}

test "DFlash 2 min-p removes low-probability tokens within the nucleus" {
    var top: eng.Top128Result = .{ .val = @splat(-std.math.inf(f32)) };
    for (0..16) |i| {
        top.idx[i] = @intCast(i);
        top.val[i] = if (i == 0) 0 else @log(@as(f32, 0.08));
    }
    SpecEngine.truncateProposal(&top, 1);
    var probs: [128]f32 = undefined;
    try std.testing.expectEqual(@as(usize, 1), SpecEngine.top128Distribution(&top, 1, 1, 0, &probs));
    try std.testing.expectEqual(@as(f32, 1), probs[0]);
}

test "DFlash 2 selector scores the conditional codebooks before applying softcap" {
    const row_bytes = mdl.DFLASH_RANK / 32 * 34;
    var prev: [2 * row_bytes]u8 = @splat(0);
    var next: [mdl.DFLASH_TOPK * row_bytes]u8 = @splat(0);
    // A unit Q8_0 scale and one nonzero component per selected row.
    std.mem.writeInt(u16, prev[row_bytes..][0..2], @bitCast(@as(f16, 1)), .little);
    prev[row_bytes + 2] = 2;
    std.mem.writeInt(u16, next[3 * row_bytes ..][0..2], @bitCast(@as(f16, 1)), .little);
    next[3 * row_bytes + 2] = 20;
    var model: mdl.DflashWeights = undefined;
    model.predecessor = &prev;
    model.successor = &next;
    model.predecessor_type = .q8_0;
    model.successor_type = .q8_0;
    model.predecessor_row_bytes = row_bytes;
    model.successor_row_bytes = row_bytes;
    var gate: [mdl.DFLASH_RANK]f32 = @splat(0);
    gate[0] = 1;
    var ids: [mdl.DFLASH_TOPK]i32 = undefined;
    for (&ids, 0..) |*id, i| id.* = @intCast(i);
    var unary: [mdl.DFLASH_TOPK]f32 = @splat(-2);
    unary[0] = 12;
    const no_correction = SpecEngine.dflashProposal(&model, 0, &gate, &ids, &unary);
    const corrected = SpecEngine.dflashProposal(&model, 1, &gate, &ids, &unary);
    try std.testing.expectEqual(@as(i32, 0), no_correction.idx[0]);
    try std.testing.expectEqual(@as(i32, 3), corrected.idx[0]);
    try std.testing.expectApproxEqAbs(mdl.SOFTCAP * std.math.tanh(@as(f32, 38) / mdl.SOFTCAP), corrected.val[0], 1e-6);
}

test "adaptive DFlash 2 verify budget trims low-accept streams and snaps back up on full accept" {
    var se: SpecEngine = .{
        .model = undefined,
        .engine = undefined,
        .io = undefined,
    };
    // Starts optimistic at M=8 (k_max=7).
    try std.testing.expectEqual(@as(usize, 7), se.selectDraftChainLimit());
    // Low-acceptance thinking steps drop budget M=8 -> M=6 -> M=4.
    se.observeAcceptance(7, 1);
    se.observeAcceptance(7, 1);
    try std.testing.expectEqual(@as(usize, 5), se.selectDraftChainLimit());
    se.observeAcceptance(5, 1);
    se.observeAcceptance(5, 1);
    se.observeAcceptance(5, 1);
    try std.testing.expectEqual(@as(usize, 3), se.selectDraftChainLimit());
    // A single full-block accept immediately snaps back to M=8 (k_max=7).
    se.observeAcceptance(3, 3);
    try std.testing.expectEqual(@as(usize, 7), se.selectDraftChainLimit());
    // Disabling adaptive_verify pins full M=8 regardless of EMA.
    se.adaptive_verify = false;
    se.ema_accepted = 0.5;
    se.last_full_accept = false;
    try std.testing.expectEqual(@as(usize, 7), se.selectDraftChainLimit());
}
