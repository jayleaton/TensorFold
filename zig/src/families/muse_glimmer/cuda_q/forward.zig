//! Muse Glimmer 1.5 forward pass: prompt prefill, decode/verify, and slot-independent CUDA graphs.
const std = @import("std");
const cuda = @import("cuda");
const c = @import("config.zig");
const wts = @import("weights.zig");
const kern = @import("kernels.zig");
const mdl = @import("model.zig");
const fmeta = @import("forward_meta.zig");
const tail = @import("prompt_tail.zig");
const vision = @import("muse_glimmer_vision");

const Stream = cuda.Stream;
const Model = mdl.Model;
const Chain = mdl.Chain;
const prompt_rows = mdl.prompt_rows;
const round_rows = mdl.round_rows;
const ring = mdl.ring;
const attn_q2_g: f32 = 64.0; // static two-term NVFP4 scale for o_proj input (2.8x headroom over max gated attn amax)

const Pass = struct {
    m: *const Model,
    k: *const kern.Kernels,
    s: Stream,
    chains: []const Chain,
    rows: usize,
    prompt: bool,
    graphed: bool = false,
    has_tree: bool = false,

    fn project(p: Pass, w: wts.Proj, x: u64, out: u64, rows: usize) !void {
        const lin = p.k.linear();
        const in: cuda.qlinear.Rows = .{ .x = x, .part = p.m.s.part };
        if (p.prompt and w == .nvfp4) return lin.prompt(p.s, w, in, out, rows);
        var at: usize = 0;
        while (at < rows) : (at += round_rows) {
            const n = @min(round_rows, rows - at);
            const slice: cuda.qlinear.Rows = .{ .x = x + at * w.inputs() * 2, .part = in.part };
            try lin.decode(p.s, w, slice, out + at * w.outputs() * 2, n);
        }
    }

    fn projectMany(p: Pass, ws: []const wts.Proj, x: u64, outs: []const u64, rows: usize) !void {
        if (p.prompt) {
            for (ws, outs) |w, out| try p.project(w, x, out, rows);
            return;
        }
        const lin = p.k.linear();
        const in: cuda.qlinear.Rows = .{ .x = x, .part = p.m.s.part };
        try lin.decodeMany(p.s, ws, in, outs, rows);
    }

    fn mlpW4a16(p: Pass, l: wts.Layer, mg: u64, mu: u64, rows: usize) !void {
        const x = p.m.s;
        const inter = p.m.w.inter;
        // prompt rows: gate, up and tf_swiglu_rows in one lean launch, the separate chain's bits
        if (p.prompt and l.mlp_gate == .nvfp4 and l.mlp_up == .nvfp4 and cuda.nvfp4.Prompt.pairs(l.mlp_gate.nvfp4, l.mlp_up.nvfp4)) {
            try p.k.prompt16.swigluRows(p.s, x.x, c.hidden, rows, l.mlp_gate.nvfp4, l.mlp_up.nvfp4, x.y);
        } else {
            try p.projectMany(&.{ l.mlp_gate, l.mlp_up }, x.x, &.{ mg, mu }, rows);
            try p.k.act.swiglu(p.s, mg, inter, mu, inter, x.y, null, rows, inter);
        }
        try p.mlpDown(l, rows);
    }

    /// x.o = down(x.y): two-term W4A4 down runs on prompt and decode/verify (bit-identical); one-term prompt only.
    fn mlpDown(p: Pass, l: wts.Layer, rows: usize) !void {
        const x = p.m.s;
        if (p.k.down4 == .two and p.k.w4a4 != null and l.mlp_down == .nvfp4 and kern.W4a4.eligible2(l.mlp_down.nvfp4)) {
            return p.k.w4a4.?.rows2Sk(p.s, l.mlp_down.nvfp4, x.y, x.q4_codes, x.q4_scales, x.q4_inv, x.o, x.q4_sk, rows);
        }
        const ws = if (p.prompt and p.k.down4 != .off and p.k.w4a4 != null) mlpW4a4(l) else null;
        if (ws) |w| {
            try p.k.w4a4.?.downRows(p.s, w[2], p.k.down4, x.y, x.q4_codes, x.q4_scales, x.q4_inv, x.o, rows);
        } else try p.project(l.mlp_down, x.y, x.o, rows);
    }

    /// A prompt attention projection (qkvg, else o) on two-term W4A4 rows as TF_MG_ATTN4 takes it, or project().
    fn attnProject(p: Pass, w: wts.Proj, qkvg: bool, x: u64, out: u64, rows: usize) !void {
        if (p.prompt and p.k.attn4.takes(qkvg) and w == .nvfp4 and kern.W4a4.eligible2(w.nvfp4)) {
            if (p.k.w4a4) |*q| return q.rows2Sk(p.s, w.nvfp4, x, p.m.s.q4_codes, p.m.s.q4_scales, p.m.s.q4_inv, out, p.m.s.q4_sk, rows);
        }
        return p.project(w, x, out, rows);
    }

    fn slidingAttn(p: Pass, idx: usize, gate: ?u64, gate_ld: usize, want_q2: bool) !bool {
        const x = p.m.s;
        const m = p.m;
        const w: cuda.window_attention.Window = .{
            .h = m.w.q_heads,
            .hk = m.w.kv_heads,
            .d = c.head_dim,
            .win = c.sliding_window,
            .ring = ring,
            .scale = kern.scale,
            .gqa = true, // prompt rows on tf_wattn_gqa_128(_gate)
        };
        if (p.prompt) {
            const qb = m.w.q_width * 2;
            const have = (prompt_rows + 127) / 128 * 128 * m.w.inter;
            if (p.chains.len == 1) {
                const off = p.chains[0].slot * ring * m.w.kv_width * 2;
                const kr = m.ringOf(idx, false) + off;
                const vr = m.ringOf(idx, true) + off;
                if (m.kv_fmt == .fp8_wht) {
                    const need = @TypeOf(p.k.kv8).wattnScratchBytes(p.chains[0].p0, p.rows, c.sliding_window, m.w.kv_heads);
                    if (need <= have) {
                        if (gate) |g| {
                            if (want_q2 and p.k.kv8.hasQ2()) {
                                const rows_128 = (p.rows + 127) / 128 * 128;
                                try p.k.kv8.wattnGateFp8Q2(p.s, x.q, kr, vr, x.q4_codes, g, gate_ld, x.y, x.y + rows_128 * m.w.q_width, attn_q2_g, p.chains[0].p0, p.rows, m.w.q_heads, m.w.kv_heads, c.sliding_window, ring, 0);
                                return true;
                            }
                            try p.k.kv8.wattnGateFp8(p.s, x.q, kr, vr, x.q4_codes, g, gate_ld, x.y, p.chains[0].p0, p.rows, m.w.q_heads, m.w.kv_heads, c.sliding_window, ring);
                            return false;
                        }
                        try p.k.kv8.wattnFp8(p.s, x.q, kr, vr, x.q4_codes, x.att, p.chains[0].p0, p.rows, m.w.q_heads, m.w.kv_heads, c.sliding_window, ring);
                        return false;
                    }
                }
                if (gate) |g| {
                    try p.k.win.promptGqaGate(p.s, x.q, kr, vr, g, gate_ld, x.y, p.chains[0].p0, p.rows, w);
                    return false;
                }
                try p.k.win.prompt(p.s, x.q, kr, vr, x.att, p.chains[0].p0, p.rows, w);
                return false;
            }
            const all_fit_q2 = blk: {
                if (!(want_q2 and p.k.kv8.hasQ2() and m.kv_fmt == .fp8_wht and gate != null)) break :blk false;
                for (p.chains) |ch| if (@TypeOf(p.k.kv8).wattnScratchBytes(ch.p0, ch.tokens.len, c.sliding_window, m.w.kv_heads) > have) break :blk false;
                break :blk true;
            };
            if (all_fit_q2) {
                const rows_128 = (p.rows + 127) / 128 * 128;
                const g = gate.?;
                var row: usize = 0;
                for (p.chains) |ch| {
                    const off = ch.slot * ring * m.w.kv_width * 2;
                    const kr = m.ringOf(idx, false) + off;
                    const vr = m.ringOf(idx, true) + off;
                    const n = ch.tokens.len;
                    try p.k.kv8.wattnGateFp8Q2(p.s, x.q + row * m.w.q_width, kr, vr, x.q4_codes, g + row * gate_ld * 2, gate_ld, x.y, x.y + rows_128 * m.w.q_width, attn_q2_g, ch.p0, n, m.w.q_heads, m.w.kv_heads, c.sliding_window, ring, row);
                    row += n;
                }
                return true;
            }
            var row: usize = 0;
            for (p.chains) |ch| {
                const off = ch.slot * ring * m.w.kv_width * 2;
                const kr = m.ringOf(idx, false) + off;
                const vr = m.ringOf(idx, true) + off;
                const n = ch.tokens.len;
                if (m.kv_fmt == .fp8_wht and @TypeOf(p.k.kv8).wattnScratchBytes(ch.p0, n, c.sliding_window, m.w.kv_heads) <= have) {
                    if (gate) |g| {
                        try p.k.kv8.wattnGateFp8(p.s, x.q + row * qb, kr, vr, x.q4_codes, g + row * gate_ld * 2, gate_ld, x.y + row * qb, ch.p0, n, m.w.q_heads, m.w.kv_heads, c.sliding_window, ring);
                    } else try p.k.kv8.wattnFp8(p.s, x.q + row * qb, kr, vr, x.q4_codes, x.att + row * qb, ch.p0, n, m.w.q_heads, m.w.kv_heads, c.sliding_window, ring);
                } else if (gate) |g| {
                    try p.k.win.promptGqaGate(p.s, x.q + row * qb, kr, vr, g + row * gate_ld * 2, gate_ld, x.y + row * qb, ch.p0, n, w);
                } else try p.k.win.prompt(p.s, x.q + row * qb, kr, vr, x.att + row * qb, ch.p0, n, w);
                row += n;
            }
            return false;
        }
        var all_fit = true;
        for (p.chains) |ch| if (ch.tokens.len > cuda.window_attention.gqa_rows) {
            all_fit = false;
            break;
        };
        if (all_fit and (m.w.q_heads / m.w.kv_heads) % cuda.window_attention.gqa_heads == 0) {
            const max_s = cuda.window_attention.gqa_max_segs;
            var at: usize = 0;
            var row: usize = 0;
            while (at < p.chains.len) : (at += max_s) {
                const group = p.chains[at..@min(p.chains.len, at + max_s)];
                var sg = std.mem.zeroes(cuda.window_attention.WgqaSegs);
                for (group, 0..) |ch, j| {
                    sg.meta[j] = x.meta + (at + j) * 4;
                    sg.row0[j] = @intCast(row);
                    sg.rows[j] = @intCast(ch.tokens.len);
                    row += ch.tokens.len;
                }
                try p.k.win.decodeGqaSegs(p.s, sg, group.len, x.q, m.ringOf(idx, false), m.ringOf(idx, true), x.slot, if (p.has_tree) x.anc_mask else 0, if (p.has_tree) x.depth else 0, x.att, w);
            }
            return false;
        }
        if (p.has_tree) return error.ChainsOnly;
        try p.k.win.decode(p.s, x.q, m.ringOf(idx, false), m.ringOf(idx, true), x.att, x.pos, x.slot, w, 0, p.rows);
        return false;
    }

    fn fullAttn(p: Pass, idx: usize, gate: ?u64, gate_ld: usize, kv_only: bool) !void {
        const x = p.m.s;
        const m = p.m;
        const pe = m.pageElems();
        const kvw = m.w.kv_width;
        const qw = m.w.q_width;
        const kc = m.cache(idx, false);
        const vc = m.cache(idx, true);
        var row0: usize = 0;
        var at: usize = 0;
        while (at < p.chains.len) : (at += kern.max_segs) {
            const group = p.chains[at..@min(p.chains.len, at + kern.max_segs)];
            var sg = std.mem.zeroes(kern.AttnSegs);
            var rows: usize = 0;
            for (group, 0..) |ch, j| {
                sg.kc[j] = kc;
                sg.vc[j] = vc;
                sg.meta[j] = x.meta + (at + j) * 4;
                sg.pt[j] = if (p.graphed) x.cur_pt else m.tableOf(ch.slot);
                sg.row0[j] = @intCast(rows);
                rows += ch.tokens.len;
            }
            sg.ps = @intCast(pe);
            sg.n = @intCast(group.len);
            try p.k.kvWrite(p.s, sg, x.kv + row0 * 2 * kvw * 2, rows, kvw);
            if (!kv_only) {
                const qa = x.q + row0 * qw * 2;
                const ya = (if (gate != null) x.y else x.att) + row0 * qw * 2;
                if (p.prompt) {
                    for (group, sg.row0[0..group.len]) |ch, first| {
                        const r: usize = @intCast(first);
                        const n = ch.tokens.len;
                        if (gate) |g| {
                            try p.k.promptGate(p.s, qa + r * qw * 2, kc, vc, g + (row0 + r) * gate_ld * 2, gate_ld, ya + r * qw * 2, ch.p0, n, m.w.q_heads, m.w.kv_heads, m.tableOf(ch.slot), pe);
                        } else try p.k.prompt(p.s, qa + r * qw * 2, kc, vc, ya + r * qw * 2, ch.p0, n, m.w.q_heads, m.w.kv_heads, m.tableOf(ch.slot), pe);
                    }
                } else {
                    if (rows > mdl.attn_po_rows) return error.BadWindow;
                    const xa = x.xs + row0 * (qw / 64) * 4;
                    try p.k.attend(p.s, sg, qa, x.po, x.pm, x.pl, ya, xa, rows, m.w.q_heads, m.w.kv_heads, m.chunks(), m.chunkBlocks());
                }
            }
            row0 += rows;
        }
    }

    fn fullAttnKv8(p: Pass, idx: usize, src: cuda.qk_rows.Src, gate: ?u64, gate_ld: usize, want_q2: bool, kv_only: bool) !bool {
        _ = want_q2;
        const x = p.m.s;
        const m = p.m;
        const pb = m.pageBytes();
        const qw = m.w.q_width;
        const pl = m.cacheI8(idx);
        const fp8 = m.kv_fmt == .fp8_wht;
        const use_gqa_decode = blk: {
            if (p.prompt or (m.w.q_heads / m.w.kv_heads) % kern.kv8_mod.pattn_heads != 0) break :blk false;
            for (p.chains) |ch| if (ch.tokens.len > kern.kv8_mod.pattn_rows) break :blk false;
            break :blk true;
        };
        var row0: usize = 0;
        var at: usize = 0;
        while (at < p.chains.len) : (at += kern.kv8_mod.max_segs) {
            const group = p.chains[at..@min(p.chains.len, at + kern.kv8_mod.max_segs)];
            var sg = std.mem.zeroes(kern.AttnSegsI8);
            var rows: usize = 0;
            for (group, 0..) |ch, j| {
                sg.kc[j] = pl.kc;
                sg.vc[j] = pl.vc;
                sg.ks[j] = pl.ks;
                sg.vs[j] = pl.vs;
                sg.meta[j] = x.meta + (at + j) * 4;
                sg.pt[j] = if (p.graphed) x.cur_pt else m.tableOf(ch.slot);
                sg.row0[j] = @intCast(rows);
                rows += ch.tokens.len;
            }
            sg.ps = @intCast(pb);
            sg.n = @intCast(group.len);
            const s_grp: cuda.qk_rows.Src = .{
                .q = src.q + row0 * @as(usize, @intCast(src.q_ld)) * 2,
                .q_ld = src.q_ld,
                .q_hs = src.q_hs,
                .k = src.k + row0 * @as(usize, @intCast(src.k_ld)) * 2,
                .k_ld = src.k_ld,
                .k_hs = src.k_hs,
                .v = src.v + row0 * @as(usize, @intCast(src.v_ld)) * 2,
                .v_ld = src.v_ld,
                .v_hs = src.v_hs,
            };
            const qa = x.q + row0 * qw * 2;
            const qh: usize = if (kv_only) 0 else m.w.q_heads;
            if (fp8) {
                try p.k.kv8.qkKvFp8(p.s, s_grp, m.w.qk_norms, sg, qa, rows, qh, m.w.kv_heads, m.w.config.rms_norm_eps, !p.prompt);
            } else {
                try p.k.kv8.qkKv(p.s, s_grp, m.w.qk_norms, sg, qa, rows, qh, m.w.kv_heads, m.w.config.rms_norm_eps, !p.prompt);
            }
            if (!kv_only) {
                const ya = (if (gate != null) x.y else x.att) + row0 * qw * 2;
                if (p.prompt) {
                    for (group, sg.row0[0..group.len]) |ch, first| {
                        const r: usize = @intCast(first);
                        const n = ch.tokens.len;
                        if (fp8) {
                            if (gate) |g| {
                                try p.k.kv8.promptGateFp8(p.s, qa + r * qw * 2, pl.kc, pl.vc, g + (row0 + r) * gate_ld * 2, gate_ld, ya + r * qw * 2, ch.p0, n, m.w.q_heads, m.w.kv_heads, m.tableOf(ch.slot), pb);
                            } else try p.k.kv8.promptFp8(p.s, qa + r * qw * 2, pl.kc, pl.vc, ya + r * qw * 2, ch.p0, n, m.w.q_heads, m.w.kv_heads, m.tableOf(ch.slot), pb);
                        } else if (gate) |g| {
                            try p.k.kv8.promptGate(p.s, qa + r * qw * 2, pl.kc, pl.vc, pl.ks, pl.vs, g + (row0 + r) * gate_ld * 2, gate_ld, ya + r * qw * 2, ch.p0, n, m.w.q_heads, m.w.kv_heads, m.tableOf(ch.slot), pb);
                        } else try p.k.kv8.prompt(p.s, qa + r * qw * 2, pl.kc, pl.vc, pl.ks, pl.vs, ya + r * qw * 2, ch.p0, n, m.w.q_heads, m.w.kv_heads, m.tableOf(ch.slot), pb);
                    }
                } else if (!use_gqa_decode) {
                    if (p.has_tree) return error.ChainsOnly;
                    if (rows > mdl.attn_po_rows) return error.BadWindow;
                    if (fp8) {
                        try p.k.kv8.attendFp8(p.s, sg, qa, x.po, x.pm, x.pl, ya, rows, m.w.q_heads, m.w.kv_heads, m.chunks(), m.chunkBlocks());
                    } else {
                        try p.k.kv8.attend(p.s, sg, qa, x.po, x.pm, x.pl, ya, rows, m.w.q_heads, m.w.kv_heads, m.chunks(), m.chunkBlocks());
                    }
                }
            }
            row0 += rows;
        }
        if (use_gqa_decode and !kv_only) {
            const max_s = kern.kv8_mod.gqa_max_segs;
            var ga: usize = 0;
            var rbase: usize = 0;
            while (ga < p.chains.len) : (ga += max_s) {
                const group = p.chains[ga..@min(p.chains.len, ga + max_s)];
                var gsg = std.mem.zeroes(kern.kv8_mod.GqaSegsI8);
                for (group, 0..) |ch, j| {
                    gsg.meta[j] = x.meta + (ga + j) * 4;
                    gsg.pt[j] = if (p.graphed) x.cur_pt else m.tableOf(ch.slot);
                    gsg.row0[j] = @intCast(rbase);
                    gsg.rows[j] = @intCast(ch.tokens.len);
                    rbase += ch.tokens.len;
                }
                if (fp8) {
                    try p.k.kv8.attendGqaFp8(p.s, gsg, group.len, x.q, pl.kc, pl.vc, if (p.has_tree) x.anc_mask else 0, x.att, m.w.q_heads, m.w.kv_heads, pb);
                } else {
                    try p.k.kv8.attendGqa(p.s, gsg, group.len, x.q, pl.kc, pl.vc, pl.ks, pl.vs, if (p.has_tree) x.anc_mask else 0, x.att, m.w.q_heads, m.w.kv_heads, pb);
                }
            }
        }
        return false;
    }
};

/// Two projections in one buffer as one decode weight, on the K slices each takes alone: the same bits.
fn sliced(both: wts.Proj, one: wts.Proj) !wts.Proj {
    return .{ .nvfp4 = try cuda.qmmf.pinned(both.nvfp4, cuda.qmmf.slices(one.nvfp4)) };
}

/// gate and up when they take two-term rows (TF_MG_MLP4=two): NVFP4, one shape.
fn gateUpTwo(l: wts.Layer) ?[2]cuda.qmmf.Weight {
    if (l.mlp_gate != .nvfp4 or l.mlp_up != .nvfp4) return null;
    const g = l.mlp_gate.nvfp4;
    const u = l.mlp_up.nvfp4;
    const ok = kern.W4a4.eligible2(g) and kern.W4a4.eligible2(u) and g.n == u.n and g.k == u.k and g.n % 128 == 0;
    return if (ok) .{ g, u } else null;
}

/// The MLP's three NVFP4 weights when they take the W4A4 prompt path.
fn mlpW4a4(l: wts.Layer) ?[3]cuda.qmmf.Weight {
    if (l.mlp_gate != .nvfp4 or l.mlp_up != .nvfp4 or l.mlp_down != .nvfp4) return null;
    const ws = [3]cuda.qmmf.Weight{ l.mlp_gate.nvfp4, l.mlp_up.nvfp4, l.mlp_down.nvfp4 };
    return if (kern.W4a4.eligible(ws[0], ws[1], ws[2])) ws else null;
}

/// Prompts or decode chains; bf16 logits of rows [head0, head0 + heads), or of each of several prompts' last row.
pub fn forward(m: *Model, k: *const kern.Kernels, s: Stream, chains: []const Chain, prompt: bool, head0: usize, heads: usize) !void {
    return forwardEx(m, k, s, chains, prompt, head0, heads, false, 0);
}

pub fn forwardEx(m: *Model, k: *const kern.Kernels, s: Stream, chains: []const Chain, prompt: bool, head0: usize, heads: usize, skip_softcap: bool, fused_picks: u64) !void {
    var rows: usize = 0;
    var any_tree = false;
    for (chains) |ch| {
        if (ch.tokens.len == 0 or ch.slot >= m.slots or ch.p0 + ch.tokens.len > m.context) return error.BadChain;
        if (ch.p0 + ch.tokens.len > m.caps[ch.slot]) return error.PastPages;
        if (!prompt and ch.tokens.len + c.sliding_window > ring) return error.BadWindow;
        if (ch.parents != null) {
            if (prompt or ch.tokens.len > 16 or m.kv_fmt == .bf16) return error.ChainsOnly;
            any_tree = true;
        }
        for (ch.tokens) |t| if (t >= c.vocab) return error.InvalidMuseGlimmerToken;
        rows += ch.tokens.len;
    }
    if (rows > @as(usize, if (prompt) prompt_rows else round_rows) or (prompt and chains.len != 1 and (head0 != 0 or heads != chains.len))) return error.BadWindow;
    if (chains.len > round_rows or heads > round_rows or head0 + heads > rows) return error.BadWindow;

    try fmeta.uploadMeta(m, s, chains, rows, any_tree);

    // Single-chain/tree decode/verify (rows 1..16): replay slot-independent CUDA graph.
    const use_graph = !prompt and (!skip_softcap or fused_picks != 0) and chains.len == 1 and head0 == 0 and heads == rows and rows <= 16;
    if (use_graph) {
        const ch = chains[0];
        const g_slot = if (any_tree) &m.tree_graphs[rows] else &m.graphs[rows];
        try m.d.check(m.d.api.cuMemcpyDtoDAsync_v2(m.s.cur_pt, m.tableOf(ch.slot), m.perSlot() * 4, s.handle), "cuMemcpyDtoDAsync");
        if (g_slot.* == null or m.graph_taps != m.n_taps or m.graph_picks != fused_picks) {
            if (m.graph_taps != m.n_taps or m.graph_picks != fused_picks) m.clearGraphs();
            // Warm up once before capturing
            try forwardBody(m, k, s, chains, rows, false, 0, rows, true, skip_softcap, fused_picks, any_tree);
            try s.synchronize();
            try cuda.graph.beginCapture(s, .thread_local);
            forwardBody(m, k, s, chains, rows, false, 0, rows, true, skip_softcap, fused_picks, any_tree) catch |err| {
                if (cuda.graph.endCapture(s)) |g| {
                    var gg = g;
                    gg.deinit();
                } else |_| {}
                return err;
            };
            var g = try cuda.graph.endCapture(s);
            defer g.deinit();
            g_slot.* = try g.instantiate();
            m.graph_taps = m.n_taps;
            m.graph_picks = fused_picks;
            // Warm-up already computed this round outputs and staged tap_out; scatter taps and return!
            try fmeta.scatterTaps(m, s, ch);
            return;
        }
        try g_slot.*.?.launchOn(s);
        try fmeta.scatterTaps(m, s, ch);
        return;
    }

    try forwardBody(m, k, s, chains, rows, prompt, head0, heads, false, skip_softcap, fused_picks, any_tree);
}

fn forwardBody(m: *const Model, k: *const kern.Kernels, s: Stream, chains: []const Chain, rows: usize, prompt: bool, head0: usize, heads: usize, graphed: bool, skip_softcap: bool, fused_picks: u64, has_tree: bool) !void {
    const p: Pass = .{ .m = m, .k = k, .s = s, .chains = chains, .rows = rows, .prompt = prompt, .graphed = graphed, .has_tree = has_tree };
    const x = m.s;
    const w = m.w;
    const cfg = &w.config;

    // 1. Embeddings + weight-less RMSNorm (MuseGlimmerTextNormedEmbedding)
    if (w.embed_nvfp4) |e| {
        try k.embedNvfp4(s, x.ids, e.codes, e.scales, e.scale2, x.r, rows, c.hidden);
    } else {
        try k.embed.bf16(s, x.ids, w.embed_bf16, x.r, rows, c.hidden);
    }
    try k.norms.rms(s, x.r, .bf16, null, x.h, .bf16, rows, c.hidden, cfg.rms_norm_eps);
    // 1b. A prompt chunk's image rows replace their placeholders' embeddings (the tower ends in the same norm)
    if (prompt and chains.len == 1) if (chains[0].images) |im| try vision.spliceRows(m.d, s, im.rows, x.h, c.hidden, im.copies);

    const qw = w.q_width;
    const kvw = w.kv_width;
    const inter = w.inter;
    const q_raw = x.wide;
    const k_raw = q_raw + rows * qw * 2;
    const v_raw = k_raw + rows * kvw * 2;
    const g_raw = v_raw + rows * kvw * 2;
    const qkvg_w = 2 * qw + 2 * kvw;
    const mg = x.wide;
    const mu = x.wide + rows * inter * 2;

    // One-term W4A4 gate|up, static input_scale (TF_MG_MLP4=prompt or gate_up); the default is two-term (ffn2).
    const mlp4 = k.w4a4 != null and (k.mlp4 == .gate_up or (prompt and k.mlp4 == .prompt));
    const rope_cs_ready = prompt and k.w4a4 != null and !k.attn4.splits() and k.attn4.takes(true);
    if (rope_cs_ready) try k.w4a4.?.ropeCs(s, m.inv, x.rope_cs, x.rope_cs + rows * 64 * 4, if (chains.len == 1) chains[0].p0 else 0, rows, if (chains.len == 1) 0 else x.pos);
    var full_at: usize = 0;
    var sliding_at: usize = 0;
    var pre_q2 = false;
    var tail_sliced = false;
    for (w.layers, 0..) |l, li| {
        var cur_rows: usize = rows;
        var cur_h: u64 = x.h;
        // Pre-attention centered RMSNorm (on layers > 0, the previous layer's post-FFN norm and residual add ran it)
        if (li == 0) {
            try k.norms.rms(s, x.h, .bf16, l.input_norm, x.x, .bf16, rows, c.hidden, cfg.rms_norm_eps);
        } else {
            if (m.n_taps > 0) {
                if (graphed) {
                    if (std.mem.indexOfScalar(u32, m.taps[0..m.n_taps], @intCast(li - 1))) |ti| {
                        const h_bytes: usize = c.hidden * 2;
                        const cp: cuda.abi.Memcpy2D = .{
                            .src = x.h,
                            .src_pitch = h_bytes,
                            .dst = x.tap_out + ti * h_bytes,
                            .dst_pitch = m.tapRowBytes(),
                            .width = h_bytes,
                            .height = rows,
                        };
                        try m.d.check(m.d.api.cuMemcpy2DAsync_v2(&cp, s.handle), "cuMemcpy2DAsync");
                    }
                } else {
                    try fmeta.recordTap(m, k, s, rows, li - 1, x.h);
                }
            }
        }

        // Prompt: fused Pair2 QKVG + QK-norm/RoPE/WHT + KV write when eligible; decode/verify: qkvg_head2 / qg + FSK.
        const fuse_qkvg = rope_cs_ready and l.qkvg != null and l.qkvg.? == .nvfp4 and kern.W4a4.eligible2(l.qkvg.?.nvfp4) and l.qkvg.?.nvfp4.n == qkvg_w and c.head_dim == 128 and (l.sliding or m.kv_fmt == .fp8_wht);
        const want_q2 = prompt and m.kv_fmt == .fp8_wht and k.kv8.hasQ2() and k.attn4.takes(false) and l.o == .nvfp4 and kern.W4a4.eligible2(l.o.nvfp4) and k.w4a4 != null;
        const kv_only_fast = fuse_qkvg and !l.sliding and l.kv != null and l.kv.? == .nvfp4 and kern.W4a4.eligible2(l.kv.?.nvfp4);
        const tail_mode = if (chains.len == 1) tail.mode(prompt, li + 1 == w.layers.len, rows, heads, m.n_taps, kv_only_fast) else .all;
        const unread_last = tail_mode == .unread;
        var attn_q2 = false;
        var ag: ?u64 = if (prompt) x.wide else null;
        var gate_ld: usize = qw;
        var gate_at: u64 = g_raw;
        if (fuse_qkvg) {
            if (!pre_q2) try k.w4a4.?.quantize2(s, x.x, c.hidden, c.hidden, rows, x.q4_codes, x.q4_scales, x.q4_inv);
            const fw = l.qkvg.?.nvfp4;
            const multi = chains.len > 1;
            const pos_arr: u64 = if (multi) x.pos else 0;
            const slot_arr: u64 = if (multi) x.slot else 0;
            const p0: usize = if (multi) 0 else chains[0].p0;
            if (l.sliding) {
                const use_wattn_q2 = blk: {
                    if (!(want_q2 and m.kv_fmt == .fp8_wht)) break :blk false;
                    const have = (prompt_rows + 127) / 128 * 128 * inter;
                    for (chains) |ch| if (@TypeOf(k.kv8).wattnScratchBytes(ch.p0, ch.tokens.len, c.sliding_window, w.kv_heads) > have) break :blk false;
                    break :blk true;
                };
                const off: usize = if (multi) 0 else chains[0].slot * ring * kvw * 2;
                try k.w4a4.?.qkvg2Sliding(s, fw, x.q4_codes, x.q4_scales, x.q4_inv, w.qk_norms, x.rope_cs, x.rope_cs + rows * 64 * 4, x.q, x.wide, m.ringOf(sliding_at, false) + off, m.ringOf(sliding_at, true) + off, p0, ring, w.q_heads, w.kv_heads, cfg.rms_norm_eps, rows, use_wattn_q2, pos_arr, slot_arr);
                if (unread_last) return;
                attn_q2 = try p.slidingAttn(sliding_at, x.wide, qw, use_wattn_q2);
                sliding_at += 1;
            } else {
                const pl = m.cacheI8(full_at);
                const pt = if (multi) m.table else m.tableOf(chains[0].slot);
                const pb = m.pageBytes();
                var cur_p0: usize = p0;
                if (tail_mode != .all and kv_only_fast) {
                    try tail.writeKvOnlyFp8(m, k, s, l.kv.?.nvfp4, full_at, chains[0].slot, rows);
                    if (unread_last) return;
                    cur_rows = heads;
                    cur_h = x.h + head0 * c.hidden * 2;
                    cur_p0 = p0 + head0;
                    tail_sliced = true;
                    try k.norms.rms(s, cur_h, .bf16, l.input_norm, x.x, .bf16, cur_rows, c.hidden, cfg.rms_norm_eps);
                    try k.w4a4.?.quantize2(s, x.x, c.hidden, c.hidden, cur_rows, x.q4_codes, x.q4_scales, x.q4_inv);
                    try k.w4a4.?.qkvg2Full(s, fw, x.q4_codes, x.q4_scales, x.q4_inv, w.qk_norms, x.q, x.wide, pl.kc, pl.vc, pt, pb, cur_p0, w.q_heads, w.kv_heads, cfg.rms_norm_eps, cur_rows, want_q2, 0, 0, 0);
                } else {
                    try k.w4a4.?.qkvg2Full(s, fw, x.q4_codes, x.q4_scales, x.q4_inv, w.qk_norms, x.q, x.wide, pl.kc, pl.vc, pt, pb, p0, w.q_heads, w.kv_heads, cfg.rms_norm_eps, rows, want_q2, pos_arr, slot_arr, if (multi) m.perSlot() else 0);
                    if (unread_last) return;
                }
                if (want_q2) {
                    const rows_128 = (cur_rows + 127) / 128 * 128;
                    if (tail_sliced) {
                        try k.kv8.promptGateFp8Q2(s, x.q, pl.kc, pl.vc, x.wide, qw, x.y, x.y + rows_128 * qw, attn_q2_g, cur_p0, cur_rows, w.q_heads, w.kv_heads, pt, pb, 0);
                    } else {
                        var row: usize = 0;
                        for (chains) |ch| {
                            const n = ch.tokens.len;
                            try k.kv8.promptGateFp8Q2(s, x.q + row * qw, pl.kc, pl.vc, x.wide + row * qw * 2, qw, x.y, x.y + rows_128 * qw, attn_q2_g, ch.p0, n, w.q_heads, w.kv_heads, m.tableOf(ch.slot), pb, row);
                            row += n;
                        }
                    }
                    attn_q2 = true;
                } else if (tail_sliced) {
                    try k.kv8.promptGateFp8(s, x.q, pl.kc, pl.vc, x.wide, qw, x.y, cur_p0, cur_rows, w.q_heads, w.kv_heads, pt, pb);
                } else {
                    var row: usize = 0;
                    for (chains) |ch| {
                        const n = ch.tokens.len;
                        try k.kv8.promptGateFp8(s, x.q + row * qw * 2, pl.kc, pl.vc, x.wide + row * qw * 2, qw, x.y + row * qw * 2, ch.p0, n, w.q_heads, w.kv_heads, m.tableOf(ch.slot), pb);
                        row += n;
                    }
                }
                full_at += 1;
            }
        } else {
            const use_qkvg = !prompt and li > 0 and li + 1 < w.layers.len and k.attn4 == .qkvg_head2 and k.w4a4 != null and l.qkvg != null and l.qkvg.? == .nvfp4 and kern.W4a4.eligible2(l.qkvg.?.nvfp4);
            const use_qg = !use_qkvg and (k.attn4 == .qg or (!prompt and k.attn4 == .qkvg_head2)) and k.w4a4 != null and l.qg != null and l.kv != null and l.qg.? == .nvfp4 and kern.W4a4.eligible2(l.qg.?.nvfp4);
            const one = if (prompt and !use_qkvg and !use_qg) l.qkvg else null;
            var ld: [4]usize = .{ qw, kvw, kvw, qw };
            var at: [4]u64 = .{ q_raw, k_raw, v_raw, g_raw };
            if (use_qkvg) {
                if (!pre_q2) try k.w4a4.?.quantize2(s, x.x, c.hidden, c.hidden, rows, x.q4_codes, x.q4_scales, x.q4_inv);
                try k.w4a4.?.rows2PreSk(s, l.qkvg.?.nvfp4, x.q4_codes, x.q4_scales, x.q4_inv, l.qkvg.?.nvfp4.scale, x.wide, x.q4_sk, rows);
                ld = @splat(qkvg_w);
                at = .{ x.wide, x.wide + 2 * qw * 2, x.wide + (2 * qw + kvw) * 2, x.wide + qw * 2 };
            } else if (use_qg) {
                if (!pre_q2) try k.w4a4.?.quantize2(s, x.x, c.hidden, c.hidden, rows, x.q4_codes, x.q4_scales, x.q4_inv);
                if (!unread_last) try k.w4a4.?.rows2Pre(s, l.qg.?.nvfp4, x.q4_codes, x.q4_scales, x.q4_inv, l.qg.?.nvfp4.scale, x.wide, rows);
                const kv = x.wide + rows * 2 * qw * 2;
                try p.project(if (prompt) l.kv.? else try sliced(l.kv.?, l.k), x.x, kv, rows);
                ld = .{ 2 * qw, 2 * kvw, 2 * kvw, 2 * qw };
                at = .{ x.wide, kv, kv + kvw * 2, x.wide + qw * 2 };
            } else if (one) |f| {
                if (k.attn4.takes(true) and f == .nvfp4 and kern.W4a4.eligible2(f.nvfp4) and k.w4a4 != null) {
                    if (!pre_q2) try k.w4a4.?.quantize2(s, x.x, c.hidden, c.hidden, rows, x.q4_codes, x.q4_scales, x.q4_inv);
                    try k.w4a4.?.rows2Pre(s, f.nvfp4, x.q4_codes, x.q4_scales, x.q4_inv, f.nvfp4.scale, x.wide, rows);
                } else try p.project(f, x.x, x.wide, rows);
                ld = @splat(qkvg_w);
                at = .{ x.wide, x.wide + 2 * qw * 2, x.wide + (2 * qw + kvw) * 2, x.wide + qw * 2 };
            } else if (!prompt and l.qg != null and l.kv != null) {
                const kv = x.wide + rows * 2 * qw * 2;
                try p.project(try sliced(l.qg.?, l.q), x.x, x.wide, rows);
                try p.project(try sliced(l.kv.?, l.k), x.x, kv, rows);
                ld = .{ 2 * qw, 2 * kvw, 2 * kvw, 2 * qw };
                at = .{ x.wide, kv, kv + kvw * 2, x.wide + qw * 2 };
            } else {
                if (!unread_last) try p.projectMany(&.{ l.q, l.gate }, x.x, &.{ q_raw, g_raw }, rows);
                try p.projectMany(&.{ l.k, l.v }, x.x, &.{ k_raw, v_raw }, rows);
            }
            const src: cuda.qk_rows.Src = .{
                .q = at[0],
                .q_ld = @intCast(ld[0]),
                .q_hs = c.head_dim,
                .k = at[1],
                .k_ld = @intCast(ld[1]),
                .k_hs = c.head_dim,
                .v = at[2],
                .v_ld = @intCast(ld[2]),
                .v_hs = c.head_dim,
            };
            ag = if (prompt) at[3] else null;
            gate_ld = ld[3];
            gate_at = at[3];
            if (!l.sliding and m.kv_fmt != .bf16) {
                attn_q2 = try p.fullAttnKv8(full_at, src, ag, gate_ld, false, unread_last);
                if (unread_last) return;
                full_at += 1;
            } else {
                if (l.sliding and has_tree) {
                    try k.qk.rowsTree(s, src, w.qk_norms, m.inv, x.rope_pos, x.pos, x.slot, x.q, m.ringOf(sliding_at, false), m.ringOf(sliding_at, true), ring, w.q_heads, w.kv_heads, cfg.rms_norm_eps, rows);
                } else {
                    const qk_shape: cuda.qk_rows.Shape = .{
                        .norms = w.qk_norms,
                        .norms_bf16 = false,
                        .inv = if (l.sliding) m.inv else null,
                        .rot = if (l.sliding) c.head_dim else 0,
                        .eps = cfg.rms_norm_eps,
                        .round = false,
                    };
                    var qk_out: cuda.qk_rows.Out = .{ .q = x.q, .k = x.kv, .v = x.kv + kvw * 2, .kv_ld = 2 * kvw };
                    if (l.sliding) {
                        qk_out.kc = m.ringOf(sliding_at, false);
                        qk_out.vc = m.ringOf(sliding_at, true);
                        qk_out.len = ring;
                    }
                    try k.qk.rowsFrom(s, src, .{ .h = if (unread_last) 0 else w.q_heads, .hk = w.kv_heads, .dim = c.head_dim }, qk_shape, x.pos, x.slot, qk_out, rows);
                }
                if (l.sliding) {
                    if (unread_last) return;
                    _ = try p.slidingAttn(sliding_at, ag, gate_ld, false);
                    sliding_at += 1;
                } else {
                    try p.fullAttn(full_at, ag, gate_ld, unread_last);
                    if (unread_last) return;
                    full_at += 1;
                }
            }
        }
        // TF_MG_MLP4=two: post-attention norm, add and pre-FFN norm hand gate|up its two-term rows in one launch
        const two = if (k.mlp4 == .two and k.w4a4 != null) gateUpTwo(l) else null;
        const use_o_head2 = !attn_q2 and li > 0 and (k.attn4 == .qg or (!prompt and k.attn4 == .qkvg_head2)) and k.w4a4 != null and l.o == .nvfp4 and kern.W4a4.eligibleHead2(l.o.nvfp4);
        if (attn_q2 and two != null and cur_rows > 256) {
            const rows_128 = (cur_rows + 127) / 128 * 128;
            const ow = l.o.nvfp4;
            try k.w4a4.?.rows2PreRmsAddRmsQuant2(s, ow, x.y, x.y + rows_128 * qw, 0, ow.scale / attn_q2_g, x.o, l.post_attn_norm, cfg.post_norm_eps, cur_h, l.pre_ffn_norm, cur_h, cur_rows, cfg.rms_norm_eps, x.q4_codes, x.q4_scales, x.q4_inv, x.q4_row_state);
        } else {
            var o_fsk: ?kern.W4a4.FskPending = null;
            if (attn_q2) {
                const rows_128 = (cur_rows + 127) / 128 * 128;
                const ow = l.o.nvfp4;
                try k.w4a4.?.rows2Pre(s, ow, x.y, x.y + rows_128 * qw, 0, ow.scale / attn_q2_g, x.o, cur_rows);
            } else if (use_o_head2) {
                const o_in = if (ag == null) x.att else x.y;
                const o_gate: u64 = if (ag == null) gate_at else 0;
                o_fsk = try k.w4a4.?.oHead2SkDefer(s, o_in, o_gate, gate_ld, l.o.nvfp4, x.q4_codes, x.q4_scales, x.xs, x.o, if (prompt) 0 else x.q4_sk, cur_rows, !prompt and two != null);
            } else {
                if (ag == null) try k.act.outputGate(s, x.att, gate_at, gate_ld, c.head_dim, x.y, null, cur_rows, w.q_heads, c.head_dim);
                try p.attnProject(l.o, false, x.y, x.o, cur_rows);
            }
            if (two != null) {
                if (o_fsk) |fp| {
                    try k.w4a4.?.rmsAddRmsQuant2Fsk(s, x.o, fp, l.post_attn_norm, cfg.post_norm_eps, cur_h, l.pre_ffn_norm, cur_h, null, cur_rows, c.hidden, cfg.rms_norm_eps, x.q4_codes, x.q4_scales, x.q4_inv);
                } else try k.w4a4.?.rmsAddRmsQuant2(s, x.o, l.post_attn_norm, cfg.post_norm_eps, cur_h, l.pre_ffn_norm, cur_h, null, cur_rows, c.hidden, cfg.rms_norm_eps, x.q4_codes, x.q4_scales, x.q4_inv);
            } else try k.norms.rmsAddRmsH(s, x.o, l.post_attn_norm, cfg.post_norm_eps, cur_h, l.pre_ffn_norm, x.x, null, cur_rows, c.hidden, cfg.rms_norm_eps);
        }

        // SwiGLU MLP + post-FFN centered RMSNorm (eps=1e-8)
        const next_norm = if (li + 1 < w.layers.len) w.layers[li + 1].input_norm else w.final_norm_scaled;
        const next_qkvg = if (k.w4a4 != null and ((prompt and li + 1 < w.layers.len and !k.attn4.splits() and k.attn4.takes(true)) or (!prompt and li + 2 < w.layers.len and k.attn4 == .qkvg_head2))) blk: {
            const nl = w.layers[li + 1];
            break :blk nl.qkvg != null and nl.qkvg.? == .nvfp4 and kern.W4a4.eligible2(nl.qkvg.?.nvfp4);
        } else false;
        const next_qg = if (!next_qkvg and li + 1 < w.layers.len and k.w4a4 != null and ((prompt and k.attn4.splits()) or (!prompt and (k.attn4 == .qg or k.attn4 == .qkvg_head2)))) blk: {
            const nl = w.layers[li + 1];
            break :blk nl.qg != null and nl.kv != null and nl.qg.? == .nvfp4 and kern.W4a4.eligible2(nl.qg.?.nvfp4);
        } else false;
        const next_head_q2 = li + 1 == w.layers.len and heads == rows and head0 == 0 and (!prompt or chains.len == 1) and
            k.mlp4 == .two and k.w4a4 != null and w.head == .nvfp4 and kern.W4a4.eligible2(w.head.nvfp4);
        const fuse_next = next_qkvg or next_qg or next_head_q2;
        var post_fused = false;
        var down_fsk: ?kern.W4a4.FskPending = null;
        const w4a4 = if (mlp4) mlpW4a4(l) else null;
        if (two) |gu| {
            // Fused gate|up + SwiGLU + two-term NVFP4 quant (g = 4 / down.act) into x.y -> down (Last-K fused on prompt, FSK on decode).
            if (k.down4 == .two and l.mlp_down == .nvfp4 and kern.W4a4.eligible2(l.mlp_down.nvfp4) and l.mlp_down.nvfp4.act > 0) {
                const down = l.mlp_down.nvfp4;
                const g_out: f32 = 4.0 / down.act;
                const pad_rows = (cur_rows + 127) / 128 * 128;
                const codes_out = x.y;
                const sf_out = x.y + std.mem.alignForward(usize, pad_rows * m.w.inter, 256);
                try k.w4a4.?.gateUp2RowsQ2(s, gu[0], gu[1], x.q4_codes, x.q4_scales, x.q4_inv, g_out, codes_out, sf_out, cur_rows);
                if (prompt and next_qkvg and cur_rows > 256) {
                    try k.w4a4.?.rows2PreRmsAddRmsQuant2(s, down, codes_out, sf_out, 0, down.scale / g_out, x.o, l.post_ffn_norm, cfg.post_norm_eps, cur_h, next_norm, cur_h, cur_rows, cfg.rms_norm_eps, x.q4_codes, x.q4_scales, x.q4_inv, x.q4_row_state);
                    post_fused = true;
                    pre_q2 = true;
                } else if (prompt) {
                    try k.w4a4.?.rows2Pre(s, down, codes_out, sf_out, 0, down.scale / g_out, x.o, cur_rows);
                } else {
                    down_fsk = try k.w4a4.?.rows2PreSkDefer(s, down, codes_out, sf_out, 0, down.scale / g_out, x.o, x.q4_sk, cur_rows, fuse_next);
                }
            } else if ((prompt or cur_rows > 16) and k.down4 == .two and l.mlp_down == .nvfp4 and kern.W4a4.eligible2(l.mlp_down.nvfp4)) {
                try k.w4a4.?.gateUp2RowsAmax(m.d, s, gu[0], gu[1], x.y, x.xs, x.q4_codes, x.q4_scales, x.q4_inv, cur_rows);
                try k.w4a4.?.rows2AmaxSk(s, l.mlp_down.nvfp4, x.y, x.xs, x.q4_codes, x.q4_scales, x.q4_inv, x.o, if (prompt) 0 else x.q4_sk, cur_rows);
            } else {
                try k.w4a4.?.gateUp2Rows(s, gu[0], gu[1], x.y, x.q4_codes, x.q4_scales, x.q4_inv, cur_rows);
                try p.mlpDown(l, cur_rows);
            }
        } else if (w4a4) |ws| {
            if (k.mlp4 == .gate_up) {
                try k.w4a4.?.gateUp(s, x.x, ws[0], ws[1], x.y, x.q4_codes, x.q4_scales, cur_rows);
                try p.project(l.mlp_down, x.y, x.o, cur_rows);
            } else {
                // down stays W4A16 unless TF_MG_DOWN4 (one-term KL 0.035 / two-term 0.029 vs W4A16, 60 prompts)
                const d4 = k.down4 != .off;
                try k.w4a4.?.mlp(s, .static, x.x, ws[0], ws[1], if (d4) ws[2] else null, k.down4, x.y, x.q4_codes, x.q4_scales, x.q4_inv, x.o, cur_rows);
                if (!d4) try p.project(l.mlp_down, x.y, x.o, cur_rows);
            }
        } else try p.mlpW4a16(l, mg, mu, cur_rows);
        // Post-FFN norm, residual add, and next input (or final) norm; fuse next two-term attention/head quant when active.
        if (!post_fused) {
            if (fuse_next) {
                const next_y: ?u64 = if (next_qkvg or next_head_q2) null else x.x;
                if (down_fsk) |fp| {
                    try k.w4a4.?.rmsAddRmsQuant2Fsk(s, x.o, fp, l.post_ffn_norm, cfg.post_norm_eps, cur_h, next_norm, cur_h, next_y, cur_rows, c.hidden, cfg.rms_norm_eps, x.q4_codes, x.q4_scales, x.q4_inv);
                } else try k.w4a4.?.rmsAddRmsQuant2(s, x.o, l.post_ffn_norm, cfg.post_norm_eps, cur_h, next_norm, cur_h, next_y, cur_rows, c.hidden, cfg.rms_norm_eps, x.q4_codes, x.q4_scales, x.q4_inv);
                pre_q2 = true;
            } else {
                try k.norms.rmsAddRmsH(s, x.o, l.post_ffn_norm, cfg.post_norm_eps, cur_h, next_norm, x.x, null, cur_rows, c.hidden, cfg.rms_norm_eps);
                pre_q2 = false;
            }
        }
    }

    // Final residual add + standard RMSNorm (pre-scaled by output_multiplier): the last layer's fused norm ran it
    if (w.layers.len == 0) {
        try k.norms.rms(s, x.h, .bf16, w.final_norm_scaled, x.x, .bf16, rows, c.hidden, cfg.rms_norm_eps);
    }

    if (heads == 0) return;
    var hx = x.x + (if (tail_sliced) @as(usize, 0) else head0) * c.hidden * 2;
    if (prompt and chains.len > 1) {
        const row_b: usize = c.hidden * 2;
        var end: usize = 0;
        for (chains, 0..) |ch, j| {
            end += ch.tokens.len;
            try m.d.check(m.d.api.cuMemcpyDtoDAsync_v2(x.r + j * row_b, x.x + (end - 1) * row_b, row_b, s.handle), "cuMemcpyDtoDAsync");
        }
        hx = x.r;
    }
    if (fused_picks != 0 and k.mlp4 == .two and k.w4a4 != null and w.head == .nvfp4 and kern.W4a4.eligible2(w.head.nvfp4)) {
        if (pre_q2) {
            try k.w4a4.?.rows2ArgmaxSoftcapPre(s, w.head.nvfp4, x.q4_codes, x.q4_scales, x.q4_inv, cfg.final_logit_softcapping, x.logits, fused_picks, heads);
        } else {
            try k.w4a4.?.rows2ArgmaxSoftcap(s, w.head.nvfp4, hx, x.q4_codes, x.q4_scales, x.q4_inv, cfg.final_logit_softcapping, x.logits, fused_picks, heads);
        }
        return;
    }
    if (k.mlp4 == .two and k.w4a4 != null and w.head == .nvfp4 and kern.W4a4.eligible2(w.head.nvfp4)) {
        if (!skip_softcap and heads > 16) {
            if (pre_q2) {
                try k.w4a4.?.rows2PreSoftcap(s, w.head.nvfp4, x.q4_codes, x.q4_scales, x.q4_inv, cfg.final_logit_softcapping, x.logits, heads);
            } else {
                try k.w4a4.?.rows2Softcap(s, w.head.nvfp4, hx, x.q4_codes, x.q4_scales, x.q4_inv, cfg.final_logit_softcapping, x.logits, heads);
            }
            return;
        }
        if (pre_q2) {
            try k.w4a4.?.rows2Pre(s, w.head.nvfp4, x.q4_codes, x.q4_scales, x.q4_inv, w.head.nvfp4.scale, x.logits, heads);
        } else {
            try k.w4a4.?.rows2(s, w.head.nvfp4, hx, x.q4_codes, x.q4_scales, x.q4_inv, x.logits, heads);
        }
    } else {
        try k.linear().decode(s, w.head, .{ .x = hx, .part = x.part }, x.logits, heads);
    }
    if (!skip_softcap) try k.act.softcap(s, x.logits, x.logits, heads, c.vocab, cfg.final_logit_softcapping);
}
