#pragma once

// Fused Inkling 2 glue op chains for the Vulkan backend.
// Included inside ggml-vulkan.cpp so it shares pipeline creation, dispatch and shader blobs directly.

static constexpr int GGML_VK_INKLING2_CONV_STATE_MAX_D = 8;
static constexpr int GGML_VK_INKLING2_MIX_MAX_STATES   = 16;
static constexpr int GGML_VK_INKLING2_MIX_MAX_QUERIES  = 4;
static constexpr int GGML_VK_INKLING2_CTRL_MAX_TOK     = 8;

static bool ggml_vk_inkling2_is_f32_rows(const ggml_tensor * t) {
    return t->type == GGML_TYPE_F32 && t->nb[0] == sizeof(float);
}

static bool ggml_vk_inkling2_same_or_disjoint(const ggml_tensor * dst, const ggml_tensor * src) {
    if (!ggml_vk_tensors_overlap(dst, src, false)) {
        return true;
    }
    return dst->data == src->data && ggml_are_same_shape(dst, src) && ggml_are_same_stride(dst, src);
}

static bool ggml_vk_inkling2_outside(const ggml_cgraph * cgraph, int i, int n,
                                     std::initializer_list<const ggml_tensor *> tensors) {
    for (const ggml_tensor * t : tensors) {
        if (!t) {
            continue;
        }
        for (int k = i; k < i + n && k < cgraph->n_nodes; ++k) {
            if (cgraph->nodes[k] == t) {
                return false;
            }
        }
    }
    return true;
}

static bool ggml_vk_inkling2_permute_axes(const ggml_tensor * t, int a0, int a1, int a2, int a3) {
    return t->op == GGML_OP_PERMUTE &&
           ggml_get_op_params_i32(t, 0) == a0 &&
           ggml_get_op_params_i32(t, 1) == a1 &&
           ggml_get_op_params_i32(t, 2) == a2 &&
           ggml_get_op_params_i32(t, 3) == a3;
}

static vk_subbuffer ggml_vk_inkling2_subbuf(const ggml_backend_vk_context * ctx,
                                            const ggml_tensor * tensor,
                                            uint32_t & out_elem_off) {
    vk_subbuffer sb = ggml_vk_tensor_subbuffer(ctx, tensor, /*allow_misalign=*/true);
    const size_t misalign_bytes = sb.size - ggml_nbytes(tensor);
    const size_t elem_size = ggml_type_size(tensor->type);
    GGML_ASSERT(misalign_bytes % elem_size == 0);
    out_elem_off = static_cast<uint32_t>(misalign_bytes / elem_size);
    return sb;
}

static std::array<uint32_t, 3> ggml_vk_inkling2_grid(const ggml_backend_vk_context * ctx, uint64_t total_wgs) {
    const uint32_t max_x = std::min<uint32_t>(ctx->device->properties.limits.maxComputeWorkGroupCount[0], 65535u);
    if (total_wgs <= max_x) {
        return { static_cast<uint32_t>(total_wgs), 1u, 1u };
    }
    const uint32_t gy = static_cast<uint32_t>((total_wgs + max_x - 1) / max_x);
    const uint32_t gx = static_cast<uint32_t>((total_wgs + gy - 1) / gy);
    return { gx, gy, 1u };
}

static const char * ggml_vk_inkling2_name(ggml_vk_inkling2_type type) {
    switch (type) {
        case GGML_VK_INKLING2_CLIP:       return "INKLING2_CLIP";
        case GGML_VK_INKLING2_SITU:       return "INKLING2_SITU";
        case GGML_VK_INKLING2_CONV:       return "INKLING2_CONV";
        case GGML_VK_INKLING2_CONV_STATE: return "INKLING2_CONV_STATE";
        case GGML_VK_INKLING2_CONV_DYN:   return "INKLING2_CONV_DYN";
        case GGML_VK_INKLING2_MIX:        return "INKLING2_MIX";
        case GGML_VK_INKLING2_CTRL_DOWN:  return "INKLING2_CTRL_DOWN";
        case GGML_VK_INKLING2_CTRL_OUT:   return "INKLING2_CTRL_OUT";
        case GGML_VK_INKLING2_CTRL_NORM:  return "INKLING2_CTRL_NORM";
        case GGML_VK_INKLING2_CTRL_TAIL:  return "INKLING2_CTRL_TAIL";
        case GGML_VK_INKLING2_RELBIAS:    return "INKLING2_RELBIAS";
        case GGML_VK_INKLING2_RELBIAS_FA: return "INKLING2_RELBIAS_FA";
        case GGML_VK_INKLING2_MOE_SUM:    return "INKLING2_MOE_SUM";
        default:                          return nullptr;
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// CLIP: y = a * clamp(c / (sqrt(sum(a^2))*s0 + s1), lo, hi), a = x * w (w optional)

static bool ggml_vk_inkling2_match_clip(const ggml_cgraph * cgraph, int i,
                                        ggml_vk_inkling2_args & args, bool check_data) {
    const bool has_w = cgraph->nodes[i]->op == GGML_OP_MUL;
    const int  b     = has_w ? 1 : 0;

    if (has_w) {
        if (!ggml_can_fuse_subgraph(cgraph, i, {
                GGML_OP_MUL, GGML_OP_SQR, GGML_OP_SUM_ROWS, GGML_OP_SQRT, GGML_OP_SCALE,
                GGML_OP_FILL, GGML_OP_DIV, GGML_OP_CLAMP, GGML_OP_MUL
            }, { i + 8 })) {
            return false;
        }
    } else if (!ggml_can_fuse_subgraph(cgraph, i, {
                GGML_OP_SQR, GGML_OP_SUM_ROWS, GGML_OP_SQRT, GGML_OP_SCALE,
                GGML_OP_FILL, GGML_OP_DIV, GGML_OP_CLAMP, GGML_OP_MUL
            }, { i + 7 })) {
        return false;
    }

    if (!ggml_check_edges(cgraph, i + b, {
            {1, 0, 0}, {2, 0, 1}, {3, 0, 2}, {4, 0, 3},
            {5, 0, 4}, {5, 1, 3}, {6, 0, 5}, {7, 1, 6}
        })) {
        return false;
    }

    ggml_tensor * const * nodes = cgraph->nodes + i;

    const ggml_tensor * a   = has_w ? nodes[0] : nodes[0]->src[0];
    const ggml_tensor * x   = has_w ? nodes[0]->src[0] : a;
    const ggml_tensor * w   = has_w ? nodes[0]->src[1] : nullptr;
    ggml_tensor       * dst = nodes[b + 7];

    if (nodes[b]->src[0] != a || dst->src[0] != a || nodes[b + 4]->view_src != nullptr) {
        return false;
    }

    if (x->type != GGML_TYPE_F32 || !ggml_is_contiguous(x) ||
        dst->type != GGML_TYPE_F32 || !ggml_is_contiguous(dst) ||
        !ggml_are_same_shape(x, dst) ||
        x->ne[0] > UINT32_MAX || ggml_nrows(x) > UINT32_MAX ||
        static_cast<uint64_t>(ggml_nelements(x)) > UINT32_MAX) {
        return false;
    }
    if (w && (!ggml_vk_inkling2_is_f32_rows(w) || w->ne[0] != x->ne[0] ||
              (w->ne[1] != 1 && w->ne[1] != x->ne[1]) || w->ne[2] != 1 || w->ne[3] != 1)) {
        return false;
    }
    if (check_data) {
        if (!ggml_vk_inkling2_same_or_disjoint(dst, x) || (w && ggml_vk_tensors_overlap(dst, w, false))) {
            return false;
        }
    }
    if (!ggml_vk_inkling2_outside(cgraph, i, b + 8, { x, w })) {
        return false;
    }

    args.type       = GGML_VK_INKLING2_CLIP;
    args.n_nodes    = b + 8;
    args.write_mask = 1ULL << (b + 7);
    args.dst        = dst;
    args.src[0]     = x;
    args.src[1]     = w;
    args.node[0]    = nodes[b + 3]; // SCALE
    args.node[1]    = nodes[b + 4]; // FILL
    args.node[2]    = nodes[b + 6]; // CLAMP
    return true;
}

static void ggml_vk_inkling2_clip(ggml_backend_vk_context * ctx, vk_context & subctx,
                                  const ggml_vk_inkling2_args & args) {
    const ggml_tensor * x   = args.src[0];
    const ggml_tensor * w   = args.src[1];
    ggml_tensor       * dst = args.dst;

    uint32_t x_off = 0, w_off = 0, dst_off = 0;
    vk_subbuffer x_buf   = ggml_vk_inkling2_subbuf(ctx, x, x_off);
    vk_subbuffer w_buf   = w ? ggml_vk_inkling2_subbuf(ctx, w, w_off) : x_buf;
    vk_subbuffer dst_buf = ggml_vk_inkling2_subbuf(ctx, dst, dst_off);

    const uint32_t nrows = static_cast<uint32_t>(ggml_nrows(x));
    vk_pipeline & pipeline = ctx->device->pipeline_inkling2_clip_f32;
    ggml_pipeline_request_descriptor_sets(ctx, pipeline, 1);

    vk_op_inkling2_clip_push_constants pc = {
        static_cast<uint32_t>(x->ne[0]),
        nrows,
        static_cast<uint32_t>(x->ne[1]),
        w ? static_cast<uint32_t>(w->ne[1]) : 1u,
        w ? static_cast<uint32_t>(w->nb[1] / sizeof(float)) : 0u,
        w ? 1u : 0u,
        x_off, w_off, dst_off,
        ggml_get_op_params_f32(args.node[0], 0),
        ggml_get_op_params_f32(args.node[0], 1),
        ggml_get_op_params_f32(args.node[1], 0),
        ggml_get_op_params_f32(args.node[2], 0),
        ggml_get_op_params_f32(args.node[2], 1),
    };
    ggml_vk_dispatch_pipeline(ctx, subctx, pipeline, { x_buf, w_buf, dst_buf }, pc, ggml_vk_inkling2_grid(ctx, nrows));
}

// ---------------------------------------------------------------------------------------------------------------------
// SITU: fused expert gate/up scaling and activation

static bool ggml_vk_inkling2_match_situ(const ggml_cgraph * cgraph, int i,
                                        ggml_vk_inkling2_args & args, bool check_data) {
    const bool gather = cgraph->nodes[i]->op == GGML_OP_REPEAT;
    const int  m      = gather ? 2 : 0;

    if (gather) {
        if (!ggml_can_fuse_subgraph(cgraph, i, {
                GGML_OP_REPEAT, GGML_OP_GET_ROWS, GGML_OP_MUL, GGML_OP_VIEW,
                GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_MUL,
                GGML_OP_VIEW, GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_MUL
            }, { i + 13 }) ||
            !ggml_check_edges(cgraph, i, { {1, 0, 0}, {2, 1, 1} })) {
            return false;
        }
    } else if (!ggml_can_fuse_subgraph(cgraph, i, {
                GGML_OP_MUL, GGML_OP_VIEW, GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE,
                GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_VIEW, GGML_OP_SCALE, GGML_OP_UNARY,
                GGML_OP_SCALE, GGML_OP_MUL
            }, { i + 11 })) {
        return false;
    }

    if (!ggml_check_edges(cgraph, i + m, {
            {1, 0, 0}, {2, 0, 1}, {3, 0, 2}, {4, 0, 3}, {5, 0, 1}, {6, 0, 4}, {6, 1, 5},
            {7, 0, 0}, {8, 0, 7}, {9, 0, 8}, {10, 0, 9}, {11, 0, 6}, {11, 1, 10}
        })) {
        return false;
    }

    ggml_tensor * const * nodes = cgraph->nodes + i + m;

    if (ggml_get_unary_op(nodes[3]) != GGML_UNARY_OP_TANH ||
        ggml_get_unary_op(nodes[5]) != GGML_UNARY_OP_SIGMOID ||
        ggml_get_unary_op(nodes[9]) != GGML_UNARY_OP_TANH) {
        return false;
    }

    const ggml_tensor * mul  = nodes[0];
    const ggml_tensor * gu   = mul->src[0];
    const ggml_tensor * gate = nodes[1];
    const ggml_tensor * up   = nodes[7];
    ggml_tensor       * dst  = nodes[11];

    const int64_t n_ff   = gate->ne[0];
    const int64_t n_used = gu->ne[1];
    const int64_t n_tok  = gu->ne[2];

    if (!ggml_vk_inkling2_is_f32_rows(gu) || gu->ne[0] != 2 * n_ff || gu->ne[3] != 1 ||
        !ggml_is_contiguous(mul) || gate->view_offs != 0 || up->view_offs != n_ff * sizeof(float) ||
        !ggml_are_same_shape(gate, up) ||
        gate->nb[1] != mul->nb[1] || gate->nb[2] != mul->nb[2] ||
        up->nb[1] != mul->nb[1] || up->nb[2] != mul->nb[2] ||
        gate->ne[1] != n_used || gate->ne[2] != n_tok ||
        dst->type != GGML_TYPE_F32 || !ggml_is_contiguous(dst) || !ggml_are_same_shape(dst, gate) ||
        static_cast<uint64_t>(ggml_nelements(dst)) > UINT32_MAX) {
        return false;
    }
    if (check_data && ggml_vk_tensors_overlap(dst, gu, false)) {
        return false;
    }

    const ggml_tensor * s_tensor   = nullptr;
    const ggml_tensor * ids_tensor = nullptr;
    if (gather) {
        const ggml_tensor * rep   = cgraph->nodes[i];
        const ggml_tensor * table = rep->src[0];
        const ggml_tensor * ids   = cgraph->nodes[i + 1]->src[1];
        if (table->type != GGML_TYPE_F32 || !ggml_is_contiguous(table) ||
            table->ne[0] != 1 || table->ne[2] != 1 || table->ne[3] != 1 ||
            rep->ne[0] != 1 || rep->ne[1] != table->ne[1] || rep->ne[2] != n_tok || rep->ne[3] != 1 ||
            ids->type != GGML_TYPE_I32 || ids->nb[0] != sizeof(int32_t) ||
            ids->ne[0] != n_used || ids->ne[1] != n_tok) {
            return false;
        }
        if (check_data && (ggml_vk_tensors_overlap(dst, table, false) || ggml_vk_tensors_overlap(dst, ids, false))) {
            return false;
        }
        s_tensor   = table;
        ids_tensor = ids;
    } else {
        const ggml_tensor * s = mul->src[1];
        if (s->type != GGML_TYPE_F32 || s->ne[0] != 1 || s->ne[1] != n_used || s->ne[2] != n_tok || s->ne[3] != 1) {
            return false;
        }
        if (check_data && ggml_vk_tensors_overlap(dst, s, false)) {
            return false;
        }
        s_tensor = s;
    }

    if (!ggml_vk_inkling2_outside(cgraph, i, m + 12, { gu, s_tensor, ids_tensor })) {
        return false;
    }

    args.type       = GGML_VK_INKLING2_SITU;
    args.n_nodes    = m + 12;
    args.write_mask = 1ULL << (m + 11);
    args.dst        = dst;
    args.src[0]     = gu;
    args.src[1]     = s_tensor;
    args.src[2]     = ids_tensor;
    args.node[0]    = nodes[2];
    args.node[1]    = nodes[4];
    args.node[2]    = nodes[8];
    args.node[3]    = nodes[10];
    args.node[4]    = gate;
    return true;
}

static void ggml_vk_inkling2_situ(ggml_backend_vk_context * ctx, vk_context & subctx,
                                  const ggml_vk_inkling2_args & args) {
    const ggml_tensor * gu   = args.src[0];
    const ggml_tensor * s    = args.src[1];
    const ggml_tensor * ids  = args.src[2];
    const ggml_tensor * gate = args.node[4];
    ggml_tensor       * dst  = args.dst;

    uint32_t gu_off = 0, s_off = 0, ids_off = 0, dst_off = 0;
    vk_subbuffer gu_buf  = ggml_vk_inkling2_subbuf(ctx, gu, gu_off);
    vk_subbuffer s_buf   = ggml_vk_inkling2_subbuf(ctx, s, s_off);
    vk_subbuffer ids_buf = ids ? ggml_vk_inkling2_subbuf(ctx, ids, ids_off) : s_buf;
    vk_subbuffer dst_buf = ggml_vk_inkling2_subbuf(ctx, dst, dst_off);

    const uint32_t n = static_cast<uint32_t>(ggml_nelements(dst));
    vk_pipeline & pipeline = ctx->device->pipeline_inkling2_situ_f32;
    ggml_pipeline_request_descriptor_sets(ctx, pipeline, 1);

    vk_op_inkling2_situ_push_constants pc = {
        static_cast<uint32_t>(gate->ne[0]),
        static_cast<uint32_t>(gate->ne[1]),
        n,
        ids ? 1u : 0u,
        gu_off, s_off, ids_off, dst_off,
        static_cast<uint32_t>(gu->nb[1] / sizeof(float)),
        static_cast<uint32_t>(gu->nb[2] / sizeof(float)),
        ids ? 0u : static_cast<uint32_t>(s->nb[1] / sizeof(float)),
        ids ? 0u : static_cast<uint32_t>(s->nb[2] / sizeof(float)),
        ids ? static_cast<uint32_t>(ids->nb[1] / sizeof(int32_t)) : 0u,
        ggml_get_op_params_f32(args.node[0], 0), ggml_get_op_params_f32(args.node[0], 1),
        ggml_get_op_params_f32(args.node[1], 0), ggml_get_op_params_f32(args.node[1], 1),
        ggml_get_op_params_f32(args.node[2], 0), ggml_get_op_params_f32(args.node[2], 1),
        ggml_get_op_params_f32(args.node[3], 0), ggml_get_op_params_f32(args.node[3], 1),
    };
    const uint64_t total_wgs = (static_cast<uint64_t>(n) + 255ull) / 256ull;
    ggml_vk_dispatch_pipeline(ctx, subctx, pipeline, { gu_buf, s_buf, ids_buf, dst_buf }, pc, ggml_vk_inkling2_grid(ctx, total_wgs));
}

// ---------------------------------------------------------------------------------------------------------------------
// Shared residual ADD helper for CONV and CONV_STATE

static const ggml_tensor * ggml_vk_inkling2_conv_residual(const ggml_cgraph * cgraph, int j) {
    if (j + 1 >= cgraph->n_nodes) {
        return nullptr;
    }
    const ggml_tensor * scale = cgraph->nodes[j];
    const ggml_tensor * add   = cgraph->nodes[j + 1];
    if (add->op != GGML_OP_ADD || add->src[1] != scale || add->src[0] == scale ||
        ggml_node_get_use_count(cgraph, j) != 1 ||
        (scale->flags & GGML_TENSOR_FLAG_OUTPUT) ||
        !(add->flags & GGML_TENSOR_FLAG_COMPUTE)) {
        return nullptr;
    }
    const ggml_tensor * res = add->src[0];
    if (res->type != GGML_TYPE_F32 || !ggml_is_contiguous(res) || !ggml_are_same_shape(res, scale) ||
        add->type != GGML_TYPE_F32 || !ggml_is_contiguous(add)) {
        return nullptr;
    }
    return res;
}

// ---------------------------------------------------------------------------------------------------------------------
// CONV: y[c, t] = (r[c, t] + sum_k x[t + k, c]*w[k, c])*s0 + s1 [+ res]

static bool ggml_vk_inkling2_match_conv(const ggml_cgraph * cgraph, int i,
                                        ggml_vk_inkling2_args & args, bool check_data) {
    if (!ggml_can_fuse_subgraph(cgraph, i, { GGML_OP_SSM_CONV, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_SCALE }, { i + 3 }) ||
        !ggml_check_edges(cgraph, i, { {1, 0, 0}, {3, 0, 2} })) {
        return false;
    }

    ggml_tensor * const * nodes = cgraph->nodes + i;

    const ggml_tensor * conv = nodes[0];
    const ggml_tensor * add  = nodes[2];
    const ggml_tensor * r    = add->src[0] == nodes[1] ? add->src[1] : (add->src[1] == nodes[1] ? add->src[0] : nullptr);
    ggml_tensor       * dst  = nodes[3];

    if (!r || r == nodes[1]) {
        return false;
    }

    const ggml_tensor * x = conv->src[0];
    const ggml_tensor * w = conv->src[1];
    const int64_t       n = ggml_nelements(conv);

    if (!ggml_vk_inkling2_is_f32_rows(x) || !ggml_vk_inkling2_is_f32_rows(w) ||
        r->type != GGML_TYPE_F32 || !ggml_is_contiguous(r) ||
        dst->type != GGML_TYPE_F32 || !ggml_is_contiguous(dst) ||
        ggml_nelements(r) != n || ggml_nelements(dst) != n ||
        x->ne[0] != w->ne[0] - 1 + conv->ne[1] || x->ne[1] != conv->ne[0] || x->ne[3] != 1 ||
        static_cast<uint64_t>(n) > UINT32_MAX) {
        return false;
    }

    const ggml_tensor * res = ggml_vk_inkling2_conv_residual(cgraph, i + 3);
    if (res) {
        dst = cgraph->nodes[i + 4];
        if (ggml_nelements(dst) != n || (check_data && !ggml_vk_inkling2_same_or_disjoint(dst, res))) {
            return false;
        }
    }

    const int n_nodes = res ? 5 : 4;
    if (!ggml_vk_inkling2_outside(cgraph, i, n_nodes, { x, w, r, res })) {
        return false;
    }
    if (check_data) {
        if (ggml_vk_tensors_overlap(dst, x, false) || ggml_vk_tensors_overlap(dst, w, false) ||
            !ggml_vk_inkling2_same_or_disjoint(dst, r)) {
            return false;
        }
    }

    args.type       = GGML_VK_INKLING2_CONV;
    args.n_nodes    = n_nodes;
    args.write_mask = 1ULL << (n_nodes - 1);
    args.dst        = dst;
    args.src[0]     = x;
    args.src[1]     = w;
    args.src[2]     = r;
    args.src[3]     = res;
    args.node[0]    = conv;
    args.node[1]    = nodes[3]; // SCALE
    return true;
}

static void ggml_vk_inkling2_conv(ggml_backend_vk_context * ctx, vk_context & subctx,
                                  const ggml_vk_inkling2_args & args) {
    const ggml_tensor * x    = args.src[0];
    const ggml_tensor * w    = args.src[1];
    const ggml_tensor * r    = args.src[2];
    const ggml_tensor * res  = args.src[3];
    const ggml_tensor * conv = args.node[0];
    ggml_tensor       * dst  = args.dst;

    uint32_t x_off = 0, w_off = 0, r_off = 0, res_off = 0, dst_off = 0;
    vk_subbuffer x_buf   = ggml_vk_inkling2_subbuf(ctx, x, x_off);
    vk_subbuffer w_buf   = ggml_vk_inkling2_subbuf(ctx, w, w_off);
    vk_subbuffer r_buf   = ggml_vk_inkling2_subbuf(ctx, r, r_off);
    vk_subbuffer res_buf = res ? ggml_vk_inkling2_subbuf(ctx, res, res_off) : r_buf;
    vk_subbuffer dst_buf = ggml_vk_inkling2_subbuf(ctx, dst, dst_off);

    const uint32_t n = static_cast<uint32_t>(ggml_nelements(conv));
    vk_pipeline & pipeline = ctx->device->pipeline_inkling2_conv_f32;
    ggml_pipeline_request_descriptor_sets(ctx, pipeline, 1);

    vk_op_inkling2_conv_push_constants pc = {
        static_cast<uint32_t>(w->ne[0]),
        static_cast<uint32_t>(conv->ne[0]),
        static_cast<uint32_t>(conv->ne[1]),
        n,
        res ? 1u : 0u,
        x_off, w_off, r_off, res_off, dst_off,
        static_cast<uint32_t>(x->nb[1] / sizeof(float)),
        static_cast<uint32_t>(x->nb[2] / sizeof(float)),
        static_cast<uint32_t>(w->nb[1] / sizeof(float)),
        ggml_get_op_params_f32(args.node[1], 0),
        ggml_get_op_params_f32(args.node[1], 1),
    };
    const uint64_t total_wgs = (static_cast<uint64_t>(n) + 255ull) / 256ull;
    ggml_vk_dispatch_pipeline(ctx, subctx, pipeline, { x_buf, w_buf, r_buf, res_buf, dst_buf }, pc, ggml_vk_inkling2_grid(ctx, total_wgs));
}

// ---------------------------------------------------------------------------------------------------------------------
// CONV_STATE: short convolution + state store

static bool ggml_vk_inkling2_match_conv_state(const ggml_cgraph * cgraph, int i,
                                              ggml_vk_inkling2_args & args, bool check_data) {
    if (!ggml_can_fuse_subgraph(cgraph, i, {
            GGML_OP_CONCAT, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_CPY,
            GGML_OP_SSM_CONV, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_SCALE
        }, { i + 2, i + 3, i + 7 }) ||
        !ggml_check_edges(cgraph, i, {
            {1, 0, 0}, {3, 0, 1}, {3, 1, 2}, {4, 0, 0}, {5, 0, 4}, {7, 0, 6}
        })) {
        return false;
    }

    ggml_tensor * const * nodes = cgraph->nodes + i;

    const ggml_tensor * x    = nodes[0];
    const ggml_tensor * last = nodes[1];
    ggml_tensor       * cpy  = nodes[3];
    const ggml_tensor * conv = nodes[4];
    const ggml_tensor * add  = nodes[6];
    ggml_tensor       * dst  = nodes[7];

    const ggml_tensor * past = x->src[0];
    const ggml_tensor * cur  = x->src[1];
    const ggml_tensor * w    = conv->src[1];
    const ggml_tensor * r    = add->src[0] == nodes[5] ? add->src[1] : (add->src[1] == nodes[5] ? add->src[0] : nullptr);

    const int64_t d_conv = w->ne[0];
    const int64_t n_c    = x->ne[1];
    const int64_t n_s    = x->ne[2];
    const int64_t n_t    = conv->ne[1];

    if (!r || ggml_get_op_params_i32(x, 0) != 0 || x->type != GGML_TYPE_F32 ||
        x->ne[0] != d_conv - 1 + n_t || conv->ne[2] != n_s || x->ne[3] != 1 ||
        d_conv < 2 || d_conv > GGML_VK_INKLING2_CONV_STATE_MAX_D ||
        !ggml_vk_inkling2_is_f32_rows(w) || w->ne[1] != n_c ||
        past->type != GGML_TYPE_F32 || past->nb[0] != sizeof(float) || past->ne[0] != d_conv - 1 ||
        cur->type != GGML_TYPE_F32 || cur->ne[0] != n_t ||
        last->ne[0] != d_conv - 1 || last->ne[1] != n_c || last->ne[2] != n_s ||
        last->view_offs != static_cast<size_t>(n_t) * sizeof(float) ||
        last->nb[1] != x->nb[1] || last->nb[2] != x->nb[2] ||
        cpy->type != GGML_TYPE_F32 || cpy->nb[0] != sizeof(float) ||
        cpy->ne[0] != (d_conv - 1) * n_c || cpy->ne[1] != n_s || cpy->ne[2] != 1 || cpy->ne[3] != 1 ||
        r->type != GGML_TYPE_F32 || !ggml_is_contiguous(r) || ggml_nelements(r) != n_c * n_t * n_s ||
        dst->type != GGML_TYPE_F32 || !ggml_is_contiguous(dst) || ggml_nelements(dst) != n_c * n_t * n_s ||
        static_cast<uint64_t>(n_c) * static_cast<uint64_t>(n_t) * static_cast<uint64_t>(n_s) > UINT32_MAX) {
        return false;
    }

    if (check_data) {
        if (n_t > 1 && (ggml_vk_tensors_overlap(dst, cur, false) || ggml_vk_tensors_overlap(dst, r, false))) {
            return false;
        }
        if (ggml_vk_tensors_overlap(cpy, past, false) || ggml_vk_tensors_overlap(cpy, cur, false) ||
            ggml_vk_tensors_overlap(cpy, w, false) || ggml_vk_tensors_overlap(cpy, r, false) ||
            ggml_vk_tensors_overlap(cpy, dst, false) || ggml_vk_tensors_overlap(dst, past, false) ||
            ggml_vk_tensors_overlap(dst, w, false) ||
            (ggml_vk_tensors_overlap(dst, r, false) && dst->data != r->data)) {
            return false;
        }
        if (ggml_vk_tensors_overlap(dst, cur, false) &&
            (cur->data != dst->data || cur->nb[1] != sizeof(float) || cur->nb[2] != dst->nb[1])) {
            return false;
        }
    }

    const ggml_tensor * res = ggml_vk_inkling2_conv_residual(cgraph, i + 7);
    ggml_tensor * scale = dst;
    if (res) {
        dst = cgraph->nodes[i + 8];
        if (check_data) {
            if ((n_t > 1 && (ggml_vk_tensors_overlap(dst, cur, false) || ggml_vk_tensors_overlap(dst, r, false))) ||
                ggml_vk_tensors_overlap(dst, past, false) || ggml_vk_tensors_overlap(dst, w, false) ||
                ggml_vk_tensors_overlap(dst, cpy, false) ||
                (ggml_vk_tensors_overlap(dst, r, false) && dst->data != r->data) ||
                !ggml_vk_inkling2_same_or_disjoint(dst, res) ||
                (ggml_vk_tensors_overlap(dst, cur, false) &&
                 (cur->data != dst->data || cur->nb[1] != sizeof(float) || cur->nb[2] != dst->nb[1])) ||
                ggml_vk_tensors_overlap(res, cpy, false)) {
                return false;
            }
        }
    }

    const int n_nodes = res ? 9 : 8;
    if (!ggml_vk_inkling2_outside(cgraph, i, n_nodes, { past, cur, w, r, res })) {
        return false;
    }

    args.type       = GGML_VK_INKLING2_CONV_STATE;
    args.n_nodes    = n_nodes;
    args.write_mask = (1ULL << 3) | (1ULL << (n_nodes - 1));
    args.dst        = dst;
    args.src[0]     = past;
    args.src[1]     = cur;
    args.src[2]     = w;
    args.src[3]     = r;
    args.node[0]    = cpy;
    args.node[1]    = x;
    args.node[2]    = scale;
    args.node[3]    = res;
    return true;
}

static void ggml_vk_inkling2_conv_state(ggml_backend_vk_context * ctx, vk_context & subctx,
                                        const ggml_vk_inkling2_args & args) {
    const ggml_tensor * past  = args.src[0];
    const ggml_tensor * cur   = args.src[1];
    const ggml_tensor * w     = args.src[2];
    const ggml_tensor * r     = args.src[3];
    const ggml_tensor * cpy   = args.node[0];
    const ggml_tensor * x     = args.node[1];
    const ggml_tensor * scale = args.node[2];
    const ggml_tensor * res   = args.node[3];
    ggml_tensor       * dst   = args.dst;

    uint32_t past_off = 0, cur_off = 0, w_off = 0, r_off = 0, res_off = 0, cell_off = 0, dst_off = 0;
    vk_subbuffer past_buf = ggml_vk_inkling2_subbuf(ctx, past, past_off);
    vk_subbuffer cur_buf  = ggml_vk_inkling2_subbuf(ctx, cur, cur_off);
    vk_subbuffer w_buf    = ggml_vk_inkling2_subbuf(ctx, w, w_off);
    vk_subbuffer r_buf    = ggml_vk_inkling2_subbuf(ctx, r, r_off);
    vk_subbuffer res_buf  = res ? ggml_vk_inkling2_subbuf(ctx, res, res_off) : r_buf;
    vk_subbuffer cell_buf = ggml_vk_inkling2_subbuf(ctx, cpy, cell_off);
    vk_subbuffer dst_buf  = ggml_vk_inkling2_subbuf(ctx, dst, dst_off);

    const uint32_t d_conv = static_cast<uint32_t>(w->ne[0]);
    const uint32_t n_c    = static_cast<uint32_t>(x->ne[1]);
    const uint32_t n_t    = static_cast<uint32_t>(x->ne[0] - (w->ne[0] - 1));
    const uint32_t n      = static_cast<uint32_t>(n_c * n_t * x->ne[2]);

    vk_pipeline & pipeline = ctx->device->pipeline_inkling2_conv_state_f32;
    ggml_pipeline_request_descriptor_sets(ctx, pipeline, 1);

    vk_op_inkling2_conv_state_push_constants pc = {
        d_conv, n_c, n_t, n,
        res ? 1u : 0u,
        past_off, cur_off, w_off, r_off, res_off, cell_off, dst_off,
        static_cast<uint32_t>(past->nb[1] / sizeof(float)),
        static_cast<uint32_t>(past->nb[2] / sizeof(float)),
        static_cast<uint32_t>(cur->nb[0] / sizeof(float)),
        static_cast<uint32_t>(cur->nb[1] / sizeof(float)),
        static_cast<uint32_t>(cur->nb[2] / sizeof(float)),
        static_cast<uint32_t>(w->nb[1] / sizeof(float)),
        static_cast<uint32_t>(cpy->nb[1] / sizeof(float)),
        ggml_get_op_params_f32(scale, 0),
        ggml_get_op_params_f32(scale, 1),
    };
    const uint64_t total_wgs = (static_cast<uint64_t>(n) + 255ull) / 256ull;
    ggml_vk_dispatch_pipeline(ctx, subctx, pipeline,
                              { past_buf, cur_buf, w_buf, r_buf, res_buf, cell_buf, dst_buf },
                              pc, ggml_vk_inkling2_grid(ctx, total_wgs));
}

// ---------------------------------------------------------------------------------------------------------------------
// CONV_DYN: CONV_STATE with per-head input-dependent taps (decode: 1 token per sequence)

static bool ggml_vk_inkling2_match_conv_dyn(const ggml_cgraph * cgraph, int i,
                                            ggml_vk_inkling2_args & args, bool check_data) {
    ggml_tensor * const * nodes   = cgraph->nodes;
    const int             n_nodes = cgraph->n_nodes;

    if (i + 6 >= n_nodes ||
        nodes[i + 1]->op != GGML_OP_VIEW || nodes[i + 2]->op != GGML_OP_VIEW ||
        nodes[i + 3]->op != GGML_OP_CPY || nodes[i + 4]->op != GGML_OP_SSM_CONV ||
        nodes[i + 5]->op != GGML_OP_RESHAPE ||
        !ggml_check_edges(cgraph, i, { {1, 0, 0}, {3, 0, 1}, {3, 1, 2}, {4, 0, 0}, {5, 0, 4} })) {
        return false;
    }

    const ggml_tensor * x      = nodes[i];
    const ggml_tensor * w      = nodes[i + 4]->src[1];
    const int64_t       d_conv = w->ne[0];
    const int64_t       n_c    = x->ne[1];
    const int64_t       n_s    = x->ne[2];

    if (d_conv < 2 || d_conv > GGML_VK_INKLING2_CONV_STATE_MAX_D || x->ne[0] != d_conv) {
        return false;
    }

    const ggml_tensor * out  = nodes[i + 5];
    const ggml_tensor * taps = nullptr;
    int j = i + 6;
    for (int64_t lag = 0; lag < d_conv; ++lag) {
        if (j + (lag == 0 ? 8 : 7) >= n_nodes) {
            return false;
        }
        const ggml_tensor * win = nodes[j];
        if (win->op != GGML_OP_VIEW || win->src[0] != x ||
            win->view_offs != static_cast<size_t>(d_conv - 1 - lag) * sizeof(float) ||
            win->ne[0] != 1 || win->ne[1] != n_c || win->ne[2] != n_s ||
            win->nb[1] != x->nb[1] || win->nb[2] != x->nb[2] ||
            nodes[j + 1]->op != GGML_OP_TRANSPOSE || nodes[j + 1]->src[0] != win ||
            nodes[j + 2]->op != GGML_OP_CONT || nodes[j + 2]->src[0] != nodes[j + 1] ||
            nodes[j + 3]->op != GGML_OP_RESHAPE || nodes[j + 3]->src[0] != nodes[j + 2]) {
            return false;
        }
        int k = j + 4;
        if (lag == 0) {
            if (nodes[k]->op != GGML_OP_RESHAPE) {
                return false;
            }
            taps = nodes[k];
            ++k;
        }
        const ggml_tensor * tap  = nodes[k];
        const ggml_tensor * mul  = nodes[k + 1];
        const ggml_tensor * term = nodes[k + 2];
        const ggml_tensor * add  = nodes[k + 3];
        if (taps->ne[1] <= 0 ||
            tap->op != GGML_OP_VIEW || tap->src[0] != taps ||
            tap->view_offs != static_cast<size_t>(lag) * sizeof(float) ||
            tap->ne[0] != 1 || tap->ne[1] != taps->ne[1] || tap->ne[2] != taps->ne[2] ||
            tap->nb[1] != taps->nb[1] || tap->nb[2] != taps->nb[2] ||
            nodes[j + 3]->ne[0] != n_c / taps->ne[1] || nodes[j + 3]->ne[1] != taps->ne[1] ||
            nodes[j + 3]->ne[2] != n_s ||
            mul->op != GGML_OP_MUL || mul->src[0] != nodes[j + 3] || mul->src[1] != tap ||
            term->op != GGML_OP_RESHAPE || term->src[0] != mul ||
            add->op != GGML_OP_ADD || add->src[0] != out || add->src[1] != term) {
            return false;
        }
        out = add;
        j = k + 4;
    }
    if (j + 1 >= n_nodes || nodes[j]->op != GGML_OP_ADD || nodes[j]->src[1] != out ||
        nodes[j + 1]->op != GGML_OP_SCALE || nodes[j + 1]->src[0] != nodes[j]) {
        return false;
    }
    const int last  = j + 1;
    const int count = last - i + 1;

    int     idxs[64];
    ggml_op ops[64];
    int     n_sub = 0;
    if (count > 64 ||
        ggml_node_get_use_count(cgraph, static_cast<int>(std::find(nodes, nodes + n_nodes, taps) - nodes)) != d_conv) {
        return false;
    }
    for (int k = 0; k < count; ++k) {
        const ggml_tensor * node = nodes[i + k];
        if (node == taps || node->src[0] == taps) {
            continue;
        }
        idxs[n_sub] = i + k;
        ops[n_sub]  = node->op;
        ++n_sub;
    }
    const int outs[3] = { i + 2, i + 3, last };
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, n_sub, ops, outs, 3)) {
        return false;
    }

    const ggml_tensor * past   = x->src[0];
    const ggml_tensor * cur    = x->src[1];
    const ggml_tensor * last_v = nodes[i + 1];
    ggml_tensor       * cpy    = nodes[i + 3];
    const ggml_tensor * r      = nodes[last - 1]->src[0];
    ggml_tensor       * dst    = nodes[last];

    const int64_t n_heads = taps->ne[1];
    if (ggml_get_op_params_i32(x, 0) != 0 || x->type != GGML_TYPE_F32 || x->ne[3] != 1 ||
        !ggml_vk_inkling2_is_f32_rows(w) || w->ne[1] != n_c ||
        past->type != GGML_TYPE_F32 || past->nb[0] != sizeof(float) || past->ne[0] != d_conv - 1 ||
        cur->type != GGML_TYPE_F32 || cur->ne[0] != 1 ||
        last_v->ne[0] != d_conv - 1 || last_v->ne[1] != n_c || last_v->ne[2] != n_s ||
        last_v->view_offs != sizeof(float) || last_v->nb[1] != x->nb[1] || last_v->nb[2] != x->nb[2] ||
        cpy->type != GGML_TYPE_F32 || cpy->nb[0] != sizeof(float) ||
        cpy->ne[0] != (d_conv - 1) * n_c || cpy->ne[1] != n_s || cpy->ne[2] != 1 || cpy->ne[3] != 1 ||
        taps->type != GGML_TYPE_F32 || !ggml_is_contiguous(taps) || taps->ne[0] != d_conv ||
        n_heads <= 0 || n_c % n_heads != 0 || taps->ne[2] != n_s || taps->ne[3] != 1 ||
        r->type != GGML_TYPE_F32 || !ggml_is_contiguous(r) || ggml_nelements(r) != n_c * n_s ||
        dst->type != GGML_TYPE_F32 || !ggml_is_contiguous(dst) || ggml_nelements(dst) != n_c * n_s ||
        static_cast<uint64_t>(n_c) * static_cast<uint64_t>(n_s) > UINT32_MAX) {
        return false;
    }
    if (check_data) {
        if (ggml_vk_tensors_overlap(cpy, past, false) || ggml_vk_tensors_overlap(cpy, cur, false) ||
            ggml_vk_tensors_overlap(cpy, w, false) || ggml_vk_tensors_overlap(cpy, r, false) ||
            ggml_vk_tensors_overlap(cpy, dst, false) || ggml_vk_tensors_overlap(cpy, taps, false) ||
            ggml_vk_tensors_overlap(dst, past, false) || ggml_vk_tensors_overlap(dst, w, false) ||
            ggml_vk_tensors_overlap(dst, taps, false) ||
            (ggml_vk_tensors_overlap(dst, r, false) && dst->data != r->data)) {
            return false;
        }
        if (ggml_vk_tensors_overlap(dst, cur, false) &&
            (cur->data != dst->data || cur->nb[1] != sizeof(float) || cur->nb[2] != dst->nb[1])) {
            return false;
        }
    }
    if (!ggml_vk_inkling2_outside(cgraph, i, count, { past, cur, w, r, taps->src[0] })) {
        return false;
    }

    args.type       = GGML_VK_INKLING2_CONV_DYN;
    args.n_nodes    = count;
    args.write_mask = (1ULL << 3) | (1ULL << (count - 1));
    args.dst        = dst;
    args.src[0]     = past;
    args.src[1]     = cur;
    args.src[2]     = w;
    args.src[3]     = r;
    args.node[0]    = cpy;
    args.node[1]    = x;
    args.node[2]    = taps;
    return true;
}

static void ggml_vk_inkling2_conv_dyn(ggml_backend_vk_context * ctx, vk_context & subctx,
                                      const ggml_vk_inkling2_args & args) {
    const ggml_tensor * past = args.src[0];
    const ggml_tensor * cur  = args.src[1];
    const ggml_tensor * w    = args.src[2];
    const ggml_tensor * r    = args.src[3];
    const ggml_tensor * cpy  = args.node[0];
    const ggml_tensor * x    = args.node[1];
    const ggml_tensor * taps = args.node[2];
    ggml_tensor       * dst  = args.dst;

    uint32_t past_off = 0, cur_off = 0, w_off = 0, tap_off = 0, r_off = 0, cell_off = 0, dst_off = 0;
    vk_subbuffer past_buf = ggml_vk_inkling2_subbuf(ctx, past, past_off);
    vk_subbuffer cur_buf  = ggml_vk_inkling2_subbuf(ctx, cur, cur_off);
    vk_subbuffer w_buf    = ggml_vk_inkling2_subbuf(ctx, w, w_off);
    vk_subbuffer tap_buf  = ggml_vk_inkling2_subbuf(ctx, taps, tap_off);
    vk_subbuffer r_buf    = ggml_vk_inkling2_subbuf(ctx, r, r_off);
    vk_subbuffer cell_buf = ggml_vk_inkling2_subbuf(ctx, cpy, cell_off);
    vk_subbuffer dst_buf  = ggml_vk_inkling2_subbuf(ctx, dst, dst_off);

    const uint32_t n_c = static_cast<uint32_t>(x->ne[1]);
    const uint32_t n   = static_cast<uint32_t>(n_c * x->ne[2]);

    vk_pipeline & pipeline = ctx->device->pipeline_inkling2_conv_dyn_f32;
    ggml_pipeline_request_descriptor_sets(ctx, pipeline, 1);

    vk_op_inkling2_conv_dyn_push_constants pc = {
        static_cast<uint32_t>(w->ne[0]),
        n_c,
        static_cast<uint32_t>(n_c / taps->ne[1]),
        n,
        past_off, cur_off, w_off, tap_off, r_off, cell_off, dst_off,
        static_cast<uint32_t>(past->nb[1] / sizeof(float)),
        static_cast<uint32_t>(past->nb[2] / sizeof(float)),
        static_cast<uint32_t>(cur->nb[1] / sizeof(float)),
        static_cast<uint32_t>(cur->nb[2] / sizeof(float)),
        static_cast<uint32_t>(w->nb[1] / sizeof(float)),
        static_cast<uint32_t>(taps->nb[1] / sizeof(float)),
        static_cast<uint32_t>(taps->nb[2] / sizeof(float)),
        static_cast<uint32_t>(cpy->nb[1] / sizeof(float)),
        ggml_get_op_params_f32(dst, 0),
        ggml_get_op_params_f32(dst, 1),
    };
    const uint64_t total_wgs = (static_cast<uint64_t>(n) + 255ull) / 256ull;
    ggml_vk_dispatch_pipeline(ctx, subctx, pipeline,
                              { past_buf, cur_buf, w_buf, tap_buf, r_buf, cell_buf, dst_buf },
                              pc, ggml_vk_inkling2_grid(ctx, total_wgs));
}

// ---------------------------------------------------------------------------------------------------------------------
// MIX: attention over depth states [p_0 .. p_{L-2}, rms_norm(x)] with n_q queries

static bool ggml_vk_inkling2_match_mix(const ggml_cgraph * cgraph, int i,
                                       ggml_vk_inkling2_args & args, bool check_data) {
    if (!ggml_can_fuse_subgraph(cgraph, i, {
            GGML_OP_RMS_NORM, GGML_OP_CONCAT, GGML_OP_TRANSPOSE, GGML_OP_CONT,
            GGML_OP_REPEAT, GGML_OP_MUL_MAT, GGML_OP_SOFT_MAX, GGML_OP_MUL_MAT
        }, { i + 7 }) ||
        !ggml_check_edges(cgraph, i, {
            {1, 1, 0}, {2, 0, 1}, {3, 0, 2}, {5, 0, 1},
            {5, 1, 4}, {6, 0, 5}, {7, 0, 3}, {7, 1, 6}
        })) {
        return false;
    }

    ggml_tensor * const * nodes = cgraph->nodes + i;

    const ggml_tensor * norm    = nodes[0];
    const ggml_tensor * concat  = nodes[1];
    const ggml_tensor * repeat  = nodes[4];
    const ggml_tensor * softmax = nodes[6];
    ggml_tensor       * dst     = nodes[7];

    const ggml_tensor * x = norm->src[0];
    const ggml_tensor * p = concat->src[0];
    const ggml_tensor * q = repeat->src[0];

    const int64_t n     = x->ne[0];
    const int64_t n_tok = x->ne[2];
    const int64_t n_st  = concat->ne[1];
    const int64_t n_q   = repeat->ne[1];

    if (ggml_get_op_params_i32(concat, 0) != 1 || softmax->src[1] || softmax->src[2] ||
        ggml_get_op_params_f32(softmax, 1) != 0.0f) {
        return false;
    }
    if (!ggml_vk_inkling2_is_f32_rows(x) || x->ne[1] != 1 || x->ne[3] != 1 ||
        !ggml_vk_inkling2_is_f32_rows(p) || p->ne[0] != n || p->ne[2] != n_tok || p->ne[3] != 1 ||
        n_st < 2 || n_st > GGML_VK_INKLING2_MIX_MAX_STATES ||
        !ggml_vk_inkling2_is_f32_rows(q) || q->ne[0] != n || q->ne[1] != n_q || q->ne[2] != 1 || q->ne[3] != 1 ||
        n_q < 1 || n_q > GGML_VK_INKLING2_MIX_MAX_QUERIES ||
        repeat->ne[2] != n_tok ||
        dst->type != GGML_TYPE_F32 || !ggml_is_contiguous(dst) ||
        dst->ne[0] != n || dst->ne[1] != n_q || dst->ne[2] != n_tok ||
        n > INT32_MAX || n_tok > UINT32_MAX ||
        static_cast<uint64_t>(n) * static_cast<uint64_t>(n_q) * static_cast<uint64_t>(n_tok) > UINT32_MAX) {
        return false;
    }
    if (check_data) {
        if (ggml_vk_tensors_overlap(dst, x, false) ||
            ggml_vk_tensors_overlap(dst, p, false) ||
            ggml_vk_tensors_overlap(dst, q, false)) {
            return false;
        }
    }
    if (!ggml_vk_inkling2_outside(cgraph, i, 8, { x, p, q })) {
        return false;
    }

    args.type       = GGML_VK_INKLING2_MIX;
    args.n_nodes    = 8;
    args.write_mask = 1ULL << 7;
    args.dst        = dst;
    args.src[0]     = p;
    args.src[1]     = x;
    args.src[2]     = q;
    args.node[0]    = norm;
    args.node[1]    = softmax;
    args.node[2]    = concat;
    return true;
}

static void ggml_vk_inkling2_mix(ggml_backend_vk_context * ctx, vk_context & subctx,
                                 const ggml_vk_inkling2_args & args) {
    const ggml_tensor * p = args.src[0];
    const ggml_tensor * x = args.src[1];
    const ggml_tensor * q = args.src[2];
    ggml_tensor       * dst = args.dst;

    const uint32_t n        = static_cast<uint32_t>(x->ne[0]);
    const uint32_t n_states = static_cast<uint32_t>(args.node[2]->ne[1]);
    const uint32_t n_tok    = static_cast<uint32_t>(x->ne[2]);
    const uint32_t n_q      = static_cast<uint32_t>(q->ne[1]);

    uint32_t p_off = 0, x_off = 0, q_off = 0, dst_off = 0;
    vk_subbuffer p_buf   = ggml_vk_inkling2_subbuf(ctx, p, p_off);
    vk_subbuffer x_buf   = ggml_vk_inkling2_subbuf(ctx, x, x_off);
    vk_subbuffer q_buf   = ggml_vk_inkling2_subbuf(ctx, q, q_off);
    vk_subbuffer dst_buf = ggml_vk_inkling2_subbuf(ctx, dst, dst_off);

    const int s_idx = n_states <= 4u ? 0 : (n_states <= 8u ? 1 : 2);
    const int q_idx = static_cast<int>(n_q - 1u);
    const bool vec4_ok = (n % 4u) == 0 &&
                         ((p_off | x_off | q_off | dst_off) & 3u) == 0 &&
                         (p->nb[1] % 16) == 0 && (p->nb[2] % 16) == 0 &&
                         (x->nb[2] % 16) == 0 && (q->nb[1] % 16) == 0;
    vk_pipeline pipeline = ctx->device->pipeline_inkling2_mix[s_idx][q_idx];
    if (n_tok <= GGML_VK_INKLING2_MIX_SG_MAX_TOK && vec4_ok && ctx->device->pipeline_inkling2_mix_sg[s_idx][q_idx]) {
        pipeline = ctx->device->pipeline_inkling2_mix_sg[s_idx][q_idx];
    }
    ggml_pipeline_request_descriptor_sets(ctx, pipeline, 1);

    vk_op_inkling2_mix_push_constants pc = {
        n, n_states, n_tok,
        p_off, x_off, q_off, dst_off,
        static_cast<uint32_t>(p->nb[1] / sizeof(float)),
        static_cast<uint32_t>(p->nb[2] / sizeof(float)),
        static_cast<uint32_t>(x->nb[2] / sizeof(float)),
        static_cast<uint32_t>(q->nb[1] / sizeof(float)),
        ggml_get_op_params_f32(args.node[0], 0),
        ggml_get_op_params_f32(args.node[1], 0),
        0u,
    };
    ggml_vk_dispatch_pipeline(ctx, subctx, pipeline, { p_buf, x_buf, q_buf, dst_buf }, pc, ggml_vk_inkling2_grid(ctx, n_tok));
}

// ---------------------------------------------------------------------------------------------------------------------
// CTRL_DOWN: h[o, t] = <W[o, :n], rms_norm(a_t)> + <W[o, n:], rms_norm(b_t)> (small batch)

static bool ggml_vk_inkling2_match_ctrl_down(const ggml_cgraph * cgraph, int i,
                                             ggml_vk_inkling2_args & args, bool check_data) {
    if (!ggml_can_fuse_subgraph(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_RMS_NORM, GGML_OP_CONCAT, GGML_OP_MUL_MAT }, { i + 3 }) ||
        !ggml_check_edges(cgraph, i, { {2, 0, 0}, {2, 1, 1}, {3, 1, 2} })) {
        return false;
    }

    ggml_tensor * const * nodes = cgraph->nodes + i;

    const ggml_tensor * a   = nodes[0]->src[0];
    const ggml_tensor * b   = nodes[1]->src[0];
    const ggml_tensor * w   = nodes[3]->src[0];
    ggml_tensor       * dst = nodes[3];

    const int64_t n     = a->ne[0];
    const int64_t n_tok = a->ne[1];

    if (n_tok > GGML_VK_INKLING2_CTRL_MAX_TOK || ggml_get_op_params_i32(nodes[2], 0) != 0) {
        return false;
    }
    if (!ggml_vk_inkling2_is_f32_rows(a) || !ggml_vk_inkling2_is_f32_rows(b) ||
        !ggml_are_same_shape(a, b) || a->ne[2] != 1 || a->ne[3] != 1 ||
        !ggml_vk_inkling2_is_f32_rows(w) || w->ne[0] != 2 * n || w->ne[2] != 1 || w->ne[3] != 1 ||
        dst->type != GGML_TYPE_F32 || !ggml_is_contiguous(dst) ||
        dst->ne[0] != w->ne[1] || dst->ne[1] != n_tok ||
        n > INT32_MAX || w->ne[1] > 65535) {
        return false;
    }
    if (check_data) {
        if (ggml_vk_tensors_overlap(dst, a, false) ||
            ggml_vk_tensors_overlap(dst, b, false) ||
            ggml_vk_tensors_overlap(dst, w, false)) {
            return false;
        }
    }
    if (!ggml_vk_inkling2_outside(cgraph, i, 4, { a, b, w })) {
        return false;
    }

    args.type       = GGML_VK_INKLING2_CTRL_DOWN;
    args.n_nodes    = 4;
    args.write_mask = 1ULL << 3;
    args.dst        = dst;
    args.src[0]     = a;
    args.src[1]     = b;
    args.src[2]     = w;
    args.node[0]    = nodes[0];
    args.node[1]    = nodes[1];
    return true;
}

static void ggml_vk_inkling2_ctrl_down(ggml_backend_vk_context * ctx, vk_context & subctx,
                                       const ggml_vk_inkling2_args & args) {
    const ggml_tensor * a   = args.src[0];
    const ggml_tensor * b   = args.src[1];
    const ggml_tensor * w   = args.src[2];
    ggml_tensor       * dst = args.dst;

    const uint32_t n     = static_cast<uint32_t>(a->ne[0]);
    const uint32_t n_out = static_cast<uint32_t>(w->ne[1]);
    const uint32_t n_tok = static_cast<uint32_t>(a->ne[1]);

    uint32_t a_off = 0, b_off = 0, w_off = 0, dst_off = 0;
    vk_subbuffer a_buf   = ggml_vk_inkling2_subbuf(ctx, a, a_off);
    vk_subbuffer b_buf   = ggml_vk_inkling2_subbuf(ctx, b, b_off);
    vk_subbuffer w_buf   = ggml_vk_inkling2_subbuf(ctx, w, w_off);
    vk_subbuffer dst_buf = ggml_vk_inkling2_subbuf(ctx, dst, dst_off);

    const uint32_t a_s1 = static_cast<uint32_t>(a->nb[1] / sizeof(float));
    const uint32_t b_s1 = static_cast<uint32_t>(b->nb[1] / sizeof(float));
    const uint32_t w_s1 = static_cast<uint32_t>(w->nb[1] / sizeof(float));
    const bool vec4_ok = (n % 4u) == 0 && ((a_off | b_off | w_off | a_s1 | b_s1 | w_s1) & 3u) == 0;
    const bool use_sg  = vec4_ok && ctx->device->pipeline_inkling2_ctrl_down_sg_f32;
    vk_pipeline pipeline = use_sg ? ctx->device->pipeline_inkling2_ctrl_down_sg_f32
                                  : ctx->device->pipeline_inkling2_ctrl_down_f32;
    ggml_pipeline_request_descriptor_sets(ctx, pipeline, 1);

    vk_op_inkling2_ctrl_down_push_constants pc = {
        n, n_out, n_tok,
        a_off, b_off, w_off, dst_off,
        a_s1, b_s1, w_s1,
        ggml_get_op_params_f32(args.node[0], 0),
        ggml_get_op_params_f32(args.node[1], 0),
    };
    const uint32_t gx = use_sg ? (n_out + GGML_VK_INKLING2_CTRL_DOWN_ROWS - 1u) / GGML_VK_INKLING2_CTRL_DOWN_ROWS : n_out;
    ggml_vk_dispatch_pipeline(ctx, subctx, pipeline, { a_buf, b_buf, w_buf, dst_buf }, pc, { gx, n_tok, 1u });
}

// ---------------------------------------------------------------------------------------------------------------------
// CTRL_OUT: y = (x - tanh(<F[r], h_t>)*x) + tanh(<G[r], h_t>)*m (small batch)

static bool ggml_vk_inkling2_match_ctrl_out(const ggml_cgraph * cgraph, int i,
                                            ggml_vk_inkling2_args & args, bool check_data) {
    if (!ggml_can_fuse_subgraph(cgraph, i, {
            GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_UNARY, GGML_OP_MUL,
            GGML_OP_SUB, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_ADD
        }, { i + 7 }) ||
        !ggml_check_edges(cgraph, i, {
            {2, 0, 0}, {3, 0, 2}, {4, 1, 3}, {5, 0, 1}, {6, 0, 5}, {7, 0, 4}, {7, 1, 6}
        })) {
        return false;
    }

    ggml_tensor * const * nodes = cgraph->nodes + i;

    if (ggml_get_unary_op(nodes[2]) != GGML_UNARY_OP_TANH ||
        ggml_get_unary_op(nodes[5]) != GGML_UNARY_OP_TANH) {
        return false;
    }

    const ggml_tensor * h   = nodes[0]->src[1];
    const ggml_tensor * f   = nodes[0]->src[0];
    const ggml_tensor * g   = nodes[1]->src[0];
    const ggml_tensor * x   = nodes[3]->src[1];
    const ggml_tensor * m   = nodes[6]->src[1];
    ggml_tensor       * dst = nodes[7];

    if (nodes[1]->src[1] != h || nodes[4]->src[0] != x ||
        !ggml_vk_inkling2_outside(cgraph, i, 8, { h, f, g, x, m })) {
        return false;
    }

    const int64_t n_h   = h->ne[0];
    const int64_t n     = dst->ne[0];
    const int64_t n_tok = dst->ne[1];

    if (n_tok > GGML_VK_INKLING2_CTRL_MAX_TOK ||
        h->type != GGML_TYPE_F32 || !ggml_is_contiguous(h) || h->ne[1] != n_tok ||
        !ggml_vk_inkling2_is_f32_rows(f) || !ggml_vk_inkling2_is_f32_rows(g) ||
        f->ne[0] != n_h || g->ne[0] != n_h || f->ne[1] != n || g->ne[1] != n ||
        f->ne[2] != 1 || g->ne[2] != 1 ||
        !ggml_vk_inkling2_is_f32_rows(x) || !ggml_vk_inkling2_is_f32_rows(m) ||
        !ggml_are_same_shape(x, dst) || !ggml_are_same_shape(m, dst) ||
        dst->type != GGML_TYPE_F32 || !ggml_is_contiguous(dst) ||
        dst->ne[2] != 1 || dst->ne[3] != 1 ||
        static_cast<uint64_t>(n) * static_cast<uint64_t>(n_tok) > UINT32_MAX) {
        return false;
    }
    if (check_data) {
        if (ggml_vk_tensors_overlap(dst, h, false) ||
            ggml_vk_tensors_overlap(dst, f, false) ||
            ggml_vk_tensors_overlap(dst, g, false) ||
            !ggml_vk_inkling2_same_or_disjoint(dst, x) ||
            !ggml_vk_inkling2_same_or_disjoint(dst, m)) {
            return false;
        }
    }

    args.type       = GGML_VK_INKLING2_CTRL_OUT;
    args.n_nodes    = 8;
    args.write_mask = 1ULL << 7;
    args.dst        = dst;
    args.src[0]     = f;
    args.src[1]     = g;
    args.src[2]     = h;
    args.src[3]     = x;
    args.node[0]    = m;
    return true;
}

static void ggml_vk_inkling2_ctrl_out(ggml_backend_vk_context * ctx, vk_context & subctx,
                                      const ggml_vk_inkling2_args & args) {
    const ggml_tensor * f   = args.src[0];
    const ggml_tensor * g   = args.src[1];
    const ggml_tensor * h   = args.src[2];
    const ggml_tensor * x   = args.src[3];
    const ggml_tensor * m   = args.node[0];
    ggml_tensor       * dst = args.dst;

    const uint32_t n      = static_cast<uint32_t>(dst->ne[0]);
    const uint32_t n_h    = static_cast<uint32_t>(h->ne[0]);
    const uint32_t n_rows = static_cast<uint32_t>(dst->ne[0] * dst->ne[1]);

    uint32_t f_off = 0, g_off = 0, h_off = 0, x_off = 0, m_off = 0, dst_off = 0;
    vk_subbuffer f_buf   = ggml_vk_inkling2_subbuf(ctx, f, f_off);
    vk_subbuffer g_buf   = ggml_vk_inkling2_subbuf(ctx, g, g_off);
    vk_subbuffer h_buf   = ggml_vk_inkling2_subbuf(ctx, h, h_off);
    vk_subbuffer x_buf   = ggml_vk_inkling2_subbuf(ctx, x, x_off);
    vk_subbuffer m_buf   = ggml_vk_inkling2_subbuf(ctx, m, m_off);
    vk_subbuffer dst_buf = ggml_vk_inkling2_subbuf(ctx, dst, dst_off);

    vk_pipeline & pipeline = ctx->device->pipeline_inkling2_ctrl_out_f32;
    ggml_pipeline_request_descriptor_sets(ctx, pipeline, 1);

    vk_op_inkling2_ctrl_out_push_constants pc = {
        n, n_h, n_rows,
        f_off, g_off, h_off, x_off, m_off, dst_off,
        static_cast<uint32_t>(f->nb[1] / sizeof(float)),
        static_cast<uint32_t>(g->nb[1] / sizeof(float)),
        static_cast<uint32_t>(x->nb[1] / sizeof(float)),
        static_cast<uint32_t>(m->nb[1] / sizeof(float)),
    };
    const uint64_t total_wgs = (static_cast<uint64_t>(n_rows) + 7ull) / 8ull;
    ggml_vk_dispatch_pipeline(ctx, subctx, pipeline,
                              { f_buf, g_buf, h_buf, x_buf, m_buf, dst_buf },
                              pc, ggml_vk_inkling2_grid(ctx, total_wgs));
}

// ---------------------------------------------------------------------------------------------------------------------
// CTRL_NORM & CTRL_TAIL: prefill controller chains (projections stay on Vulkan coopmat MUL_MAT)

static bool ggml_vk_inkling2_match_ctrl_norm(const ggml_cgraph * cgraph, int i,
                                             ggml_vk_inkling2_args & args, bool check_data) {
    if (!ggml_can_fuse_subgraph(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_RMS_NORM, GGML_OP_CONCAT }, { i + 2 }) ||
        !ggml_check_edges(cgraph, i, { {2, 0, 0}, {2, 1, 1} })) {
        return false;
    }

    ggml_tensor * const * nodes = cgraph->nodes + i;

    const ggml_tensor * a   = nodes[0]->src[0];
    const ggml_tensor * b   = nodes[1]->src[0];
    ggml_tensor       * dst = nodes[2];
    const int64_t       n   = a->ne[0];

    if (ggml_get_op_params_i32(dst, 0) != 0 ||
        !ggml_vk_inkling2_is_f32_rows(a) || !ggml_vk_inkling2_is_f32_rows(b) ||
        !ggml_are_same_shape(a, b) || a->ne[2] != 1 || a->ne[3] != 1 ||
        dst->type != GGML_TYPE_F32 || !ggml_is_contiguous(dst) ||
        dst->ne[0] != 2 * n || dst->ne[1] != a->ne[1] ||
        n > INT32_MAX || a->ne[1] > UINT32_MAX ||
        static_cast<uint64_t>(dst->ne[0]) * static_cast<uint64_t>(dst->ne[1]) > UINT32_MAX) {
        return false;
    }
    if (check_data) {
        if (ggml_vk_tensors_overlap(dst, a, false) || ggml_vk_tensors_overlap(dst, b, false)) {
            return false;
        }
    }
    if (!ggml_vk_inkling2_outside(cgraph, i, 3, { a, b })) {
        return false;
    }

    args.type       = GGML_VK_INKLING2_CTRL_NORM;
    args.n_nodes    = 3;
    args.write_mask = 1ULL << 2;
    args.dst        = dst;
    args.src[0]     = a;
    args.src[1]     = b;
    args.node[0]    = nodes[0];
    args.node[1]    = nodes[1];
    return true;
}

static void ggml_vk_inkling2_ctrl_norm(ggml_backend_vk_context * ctx, vk_context & subctx,
                                       const ggml_vk_inkling2_args & args) {
    const ggml_tensor * a   = args.src[0];
    const ggml_tensor * b   = args.src[1];
    ggml_tensor       * dst = args.dst;

    const uint32_t n     = static_cast<uint32_t>(a->ne[0]);
    const uint32_t n_tok = static_cast<uint32_t>(a->ne[1]);

    uint32_t a_off = 0, b_off = 0, dst_off = 0;
    vk_subbuffer a_buf   = ggml_vk_inkling2_subbuf(ctx, a, a_off);
    vk_subbuffer b_buf   = ggml_vk_inkling2_subbuf(ctx, b, b_off);
    vk_subbuffer dst_buf = ggml_vk_inkling2_subbuf(ctx, dst, dst_off);

    vk_pipeline & pipeline = ctx->device->pipeline_inkling2_ctrl_norm_f32;
    ggml_pipeline_request_descriptor_sets(ctx, pipeline, 1);

    vk_op_inkling2_ctrl_norm_push_constants pc = {
        n, n_tok,
        a_off, b_off, dst_off,
        static_cast<uint32_t>(a->nb[1] / sizeof(float)),
        static_cast<uint32_t>(b->nb[1] / sizeof(float)),
        static_cast<uint32_t>(dst->nb[1] / sizeof(float)),
        ggml_get_op_params_f32(args.node[0], 0),
        ggml_get_op_params_f32(args.node[1], 0),
    };
    ggml_vk_dispatch_pipeline(ctx, subctx, pipeline, { a_buf, b_buf, dst_buf }, pc, ggml_vk_inkling2_grid(ctx, n_tok));
}

static bool ggml_vk_inkling2_match_ctrl_tail(const ggml_cgraph * cgraph, int i,
                                             ggml_vk_inkling2_args & args, bool check_data) {
    if (!ggml_can_fuse_subgraph(cgraph, i, {
            GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_SUB, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_ADD
        }, { i + 5 }) ||
        !ggml_check_edges(cgraph, i, { {1, 0, 0}, {2, 1, 1}, {4, 0, 3}, {5, 0, 2}, {5, 1, 4} })) {
        return false;
    }

    ggml_tensor * const * nodes = cgraph->nodes + i;

    if (ggml_get_unary_op(nodes[0]) != GGML_UNARY_OP_TANH ||
        ggml_get_unary_op(nodes[3]) != GGML_UNARY_OP_TANH) {
        return false;
    }

    const ggml_tensor * f   = nodes[0]->src[0];
    const ggml_tensor * g   = nodes[3]->src[0];
    const ggml_tensor * x   = nodes[1]->src[1];
    const ggml_tensor * m   = nodes[4]->src[1];
    ggml_tensor       * dst = nodes[5];

    if (nodes[2]->src[0] != x || !ggml_vk_inkling2_outside(cgraph, i, 6, { f, g, x, m })) {
        return false;
    }
    if (!ggml_vk_inkling2_is_f32_rows(f) || !ggml_vk_inkling2_is_f32_rows(g) ||
        !ggml_vk_inkling2_is_f32_rows(x) || !ggml_vk_inkling2_is_f32_rows(m) ||
        !ggml_are_same_shape(f, dst) || !ggml_are_same_shape(g, dst) ||
        !ggml_are_same_shape(x, dst) || !ggml_are_same_shape(m, dst) ||
        dst->type != GGML_TYPE_F32 || !ggml_is_contiguous(dst) ||
        dst->ne[2] != 1 || dst->ne[3] != 1 ||
        static_cast<uint64_t>(ggml_nelements(dst)) > UINT32_MAX) {
        return false;
    }
    if (check_data) {
        if (!ggml_vk_inkling2_same_or_disjoint(dst, f) ||
            !ggml_vk_inkling2_same_or_disjoint(dst, g) ||
            !ggml_vk_inkling2_same_or_disjoint(dst, x) ||
            !ggml_vk_inkling2_same_or_disjoint(dst, m)) {
            return false;
        }
    }

    args.type       = GGML_VK_INKLING2_CTRL_TAIL;
    args.n_nodes    = 6;
    args.write_mask = 1ULL << 5;
    args.dst        = dst;
    args.src[0]     = f;
    args.src[1]     = g;
    args.src[2]     = x;
    args.src[3]     = m;
    return true;
}

static void ggml_vk_inkling2_ctrl_tail(ggml_backend_vk_context * ctx, vk_context & subctx,
                                       const ggml_vk_inkling2_args & args) {
    const ggml_tensor * f   = args.src[0];
    const ggml_tensor * g   = args.src[1];
    const ggml_tensor * x   = args.src[2];
    const ggml_tensor * m   = args.src[3];
    ggml_tensor       * dst = args.dst;

    const uint32_t n    = static_cast<uint32_t>(dst->ne[0]);
    const uint32_t n_el = static_cast<uint32_t>(ggml_nelements(dst));

    uint32_t f_off = 0, g_off = 0, x_off = 0, m_off = 0, dst_off = 0;
    vk_subbuffer f_buf   = ggml_vk_inkling2_subbuf(ctx, f, f_off);
    vk_subbuffer g_buf   = ggml_vk_inkling2_subbuf(ctx, g, g_off);
    vk_subbuffer x_buf   = ggml_vk_inkling2_subbuf(ctx, x, x_off);
    vk_subbuffer m_buf   = ggml_vk_inkling2_subbuf(ctx, m, m_off);
    vk_subbuffer dst_buf = ggml_vk_inkling2_subbuf(ctx, dst, dst_off);

    vk_pipeline & pipeline = ctx->device->pipeline_inkling2_ctrl_tail_f32;
    ggml_pipeline_request_descriptor_sets(ctx, pipeline, 1);

    vk_op_inkling2_ctrl_tail_push_constants pc = {
        n, n_el,
        f_off, g_off, x_off, m_off, dst_off,
        static_cast<uint32_t>(f->nb[1] / sizeof(float)),
        static_cast<uint32_t>(g->nb[1] / sizeof(float)),
        static_cast<uint32_t>(x->nb[1] / sizeof(float)),
        static_cast<uint32_t>(m->nb[1] / sizeof(float)),
    };
    const uint64_t total_wgs = (static_cast<uint64_t>(n_el) + 255ull) / 256ull;
    ggml_vk_dispatch_pipeline(ctx, subctx, pipeline,
                              { f_buf, g_buf, x_buf, m_buf, dst_buf },
                              pc, ggml_vk_inkling2_grid(ctx, total_wgs));
}

// ---------------------------------------------------------------------------------------------------------------------
// RELBIAS: attention mask + per-head relative-position bias

static bool ggml_vk_inkling2_match_relbias(const ggml_cgraph * cgraph, int i,
                                           ggml_vk_inkling2_args & args, bool check_data) {
    // SUB PERMUTE CONT GET_ROWS RESHAPE PERMUTE CONT CPY(mask -> F32) ADD [CPY(-> F16)]
    static const ggml_op ops[10] = {
        GGML_OP_SUB, GGML_OP_PERMUTE, GGML_OP_CONT, GGML_OP_GET_ROWS, GGML_OP_RESHAPE,
        GGML_OP_PERMUTE, GGML_OP_CONT, GGML_OP_CPY, GGML_OP_ADD, GGML_OP_CPY
    };

    if (i + 9 > cgraph->n_nodes) {
        return false;
    }
    const bool cast_out = i + 9 < cgraph->n_nodes &&
                          cgraph->nodes[i + 9]->op == GGML_OP_CPY &&
                          cgraph->nodes[i + 9]->src[0] == cgraph->nodes[i + 8];
    const int n_nodes = cast_out ? 10 : 9;

    const ggml_tensor * mask_f32 = cgraph->nodes[i + 7];
    if (mask_f32->op != GGML_OP_CPY || mask_f32->src[1] != mask_f32 ||
        (mask_f32->flags & GGML_TENSOR_FLAG_OUTPUT) ||
        ggml_node_get_use_count(cgraph, i + 7) != 2) {
        return false;
    }

    int     idxs[9];
    ggml_op sub_ops[9];
    int     n_sub = 0;
    for (int k = 0; k < n_nodes; ++k) {
        if (k == 7) {
            continue;
        }
        idxs[n_sub]    = i + k;
        sub_ops[n_sub] = ops[k];
        ++n_sub;
    }
    const int out = i + n_nodes - 1;
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, n_sub, sub_ops, &out, 1) ||
        !ggml_check_edges(cgraph, i, {
            {1, 0, 0}, {2, 0, 1}, {3, 0, 2}, {4, 0, 3},
            {5, 0, 4}, {6, 0, 5}, {8, 0, 6}, {8, 1, 7}
        })) {
        return false;
    }

    ggml_tensor * const * nodes = cgraph->nodes + i;

    const ggml_tensor * sub    = nodes[0];
    const ggml_tensor * tabT   = nodes[2];
    const ggml_tensor * rows   = nodes[3];
    const ggml_tensor * rows_r = nodes[4];
    const ggml_tensor * kq_b   = nodes[6];
    ggml_tensor       * dst    = nodes[n_nodes - 1];

    const ggml_tensor * tab  = sub->src[0];
    const ggml_tensor * s    = sub->src[1];
    const ggml_tensor * pos  = rows->src[1];
    const ggml_tensor * mask = mask_f32->src[0];

    const int64_t n_rows = tab->ne[0];
    const int64_t n_head = tab->ne[1];
    const int64_t n_tok  = tab->ne[2];
    const int64_t n_kv   = pos->ne[0];

    if (!ggml_vk_inkling2_permute_axes(nodes[1], 1, 0, 2, 3) ||
        !ggml_vk_inkling2_permute_axes(nodes[5], 2, 0, 1, 3) ||
        rows_r->ne[0] != n_head || rows_r->ne[1] != n_kv || rows_r->ne[2] != n_tok || rows_r->ne[3] != 1 ||
        mask_f32->type != GGML_TYPE_F32 ||
        !ggml_vk_inkling2_outside(cgraph, i, n_nodes, { tab, s, pos, mask })) {
        return false;
    }

    if (!ggml_vk_inkling2_is_f32_rows(tab) || tab->ne[3] != 1 ||
        s->type != GGML_TYPE_F32 || !ggml_is_contiguous(s) ||
        s->ne[0] != 1 || s->ne[1] != n_head || s->ne[2] != n_tok || s->ne[3] != 1 ||
        tabT->ne[0] != n_head || tabT->ne[1] != n_rows || tabT->ne[2] != n_tok ||
        pos->type != GGML_TYPE_I32 || pos->nb[0] != sizeof(int32_t) || pos->ne[1] != n_tok || pos->ne[2] != 1 ||
        kq_b->ne[0] != n_kv || kq_b->ne[1] != n_tok || kq_b->ne[2] != n_head || kq_b->ne[3] != 1 ||
        (mask->type != GGML_TYPE_F16 && mask->type != GGML_TYPE_F32) ||
        mask->nb[0] != ggml_type_size(mask->type) ||
        mask->ne[0] != n_kv || mask->ne[1] != n_tok || mask->ne[2] != 1 || mask->ne[3] != 1 ||
        (dst->type != GGML_TYPE_F16 && dst->type != GGML_TYPE_F32) || !ggml_is_contiguous(dst) ||
        !ggml_are_same_shape(dst, kq_b) ||
        n_kv > INT32_MAX || n_rows > INT32_MAX || n_tok > 65535 || n_head > 65535 ||
        (uint64_t) n_kv * (uint64_t) n_tok * (uint64_t) n_head > UINT32_MAX) {
        return false;
    }

    if (i + n_nodes < cgraph->n_nodes) {
        ggml_tensor * fa = cgraph->nodes[i + n_nodes];
        const int expected_uses = (dst->op == GGML_OP_CPY && dst->src[1] == dst) ? 2 : 1;
        if (fa->op == GGML_OP_FLASH_ATTN_EXT &&
            fa->src[3] == dst &&
            ggml_node_get_use_count(cgraph, i + n_nodes - 1) == expected_uses &&
            !(dst->flags & GGML_TENSOR_FLAG_OUTPUT) &&
            (fa->flags & GGML_TENSOR_FLAG_COMPUTE) &&
            dst->type == GGML_TYPE_F16 &&
            mask->type == GGML_TYPE_F16 &&
            fa->src[0]->type == GGML_TYPE_F32 &&
            fa->type == GGML_TYPE_F32 &&
            fa->src[0]->ne[1] == n_tok &&
            fa->src[0]->ne[2] == n_head &&
            fa->src[0]->ne[3] == 1 &&
            fa->src[1]->ne[1] == n_kv &&
            fa->src[1]->ne[3] == 1 &&
            fa->src[2]->ne[1] == n_kv &&
            fa->src[2]->ne[3] == 1 &&
            ggml_get_op_params_f32(fa, 1) == 0.0f &&
            ggml_get_op_params_f32(fa, 2) == 0.0f &&
            ggml_get_op_params_i32(fa, 4) == 0 &&
            ggml_vk_inkling2_outside(cgraph, i, n_nodes + 1, { tab, s, pos, mask, fa->src[0], fa->src[1], fa->src[2], fa->src[4] }) &&
            (!check_data || (!ggml_vk_tensors_overlap(fa, tab, false) &&
                             !ggml_vk_tensors_overlap(fa, s, false) &&
                             !ggml_vk_tensors_overlap(fa, pos, false) &&
                             !ggml_vk_tensors_overlap(fa, mask, false)))) {
            args.type       = GGML_VK_INKLING2_RELBIAS_FA;
            args.n_nodes    = n_nodes + 1;
            args.write_mask = 1ULL << n_nodes;
            args.dst        = fa;
            args.src[0]     = tab;
            args.src[1]     = s;
            args.src[2]     = pos;
            args.src[3]     = mask;
            return true;
        }
    }

    if (check_data) {
        if (ggml_vk_tensors_overlap(dst, pos, false) || ggml_vk_tensors_overlap(dst, mask, false)) {
            return false;
        }
    }

    args.type       = GGML_VK_INKLING2_RELBIAS;
    args.n_nodes    = n_nodes;
    args.write_mask = 1ULL << (n_nodes - 1);
    args.dst        = dst;
    args.src[0]     = tab;
    args.src[1]     = s;
    args.src[2]     = pos;
    args.src[3]     = mask;
    return true;
}

static void ggml_vk_inkling2_relbias(ggml_backend_vk_context * ctx, vk_context & subctx,
                                     const ggml_vk_inkling2_args & args) {
    const ggml_tensor * tab  = args.src[0];
    const ggml_tensor * s    = args.src[1];
    const ggml_tensor * pos  = args.src[2];
    const ggml_tensor * mask = args.src[3];
    ggml_tensor       * dst  = args.dst;

    const uint32_t n_rows = static_cast<uint32_t>(tab->ne[0]);
    const uint32_t n_head = static_cast<uint32_t>(tab->ne[1]);
    const uint32_t n_tok  = static_cast<uint32_t>(tab->ne[2]);
    const uint32_t n_kv   = static_cast<uint32_t>(pos->ne[0]);

    uint32_t tab_off = 0, s_off = 0, pos_off = 0, mask_off = 0, dst_off = 0;
    vk_subbuffer tab_buf  = ggml_vk_inkling2_subbuf(ctx, tab,  tab_off);
    vk_subbuffer s_buf    = ggml_vk_inkling2_subbuf(ctx, s,    s_off);
    vk_subbuffer pos_buf  = ggml_vk_inkling2_subbuf(ctx, pos,  pos_off);
    vk_subbuffer mask_buf = ggml_vk_inkling2_subbuf(ctx, mask, mask_off);
    vk_subbuffer dst_buf  = ggml_vk_inkling2_subbuf(ctx, dst,  dst_off);

    uint32_t tab_s1 = static_cast<uint32_t>(tab->nb[1] / sizeof(float));
    uint32_t tab_s2 = static_cast<uint32_t>(tab->nb[2] / sizeof(float));

    const bool overlap = ggml_vk_tensors_overlap(dst, tab, false) || ggml_vk_tensors_overlap(dst, s, false);
    if (overlap) {
        const size_t tmp_bytes = static_cast<size_t>(n_rows) * n_head * n_tok * sizeof(float);
        if (ctx->prealloc_size_x < tmp_bytes) {
            ctx->prealloc_size_x = tmp_bytes;
            ggml_vk_preallocate_buffers(ctx, subctx);
        }
        if (ctx->prealloc_x_need_sync) {
            ggml_vk_sync_buffers(ctx, subctx);
        }
        vk_pipeline & p_sub = ctx->device->pipeline_inkling2_relbias_sub_f32;
        ggml_pipeline_request_descriptor_sets(ctx, p_sub, 1);

        vk_subbuffer tmp_buf = { ctx->prealloc_x, 0, tmp_bytes };
        vk_op_inkling2_relbias_sub_push_constants pc_sub = {
            n_rows, n_head, n_tok, tab_off, s_off, tab_s1, tab_s2, 0
        };
        ggml_vk_dispatch_pipeline(ctx, subctx, p_sub, { tab_buf, s_buf, tmp_buf }, pc_sub, { n_rows, n_head, n_tok });
        ggml_vk_sync_buffers(ctx, subctx);

        tab_buf = tmp_buf;
        tab_off = 0;
        tab_s1  = n_rows;
        tab_s2  = n_rows * n_head;
        ctx->prealloc_x_need_sync = true;
    }

    const uint32_t heads_per_block = (n_tok < 8u || (uint64_t) n_tok * n_kv < 32768ull) ? 1u : n_head;
    const uint32_t n_head_blocks   = (n_head + heads_per_block - 1u) / heads_per_block;

    const int mi = mask->type == GGML_TYPE_F16 ? 0 : 1;
    const int di = dst->type  == GGML_TYPE_F16 ? 0 : 1;
    vk_pipeline & pipeline = ctx->device->pipeline_inkling2_relbias[mi][di];
    ggml_pipeline_request_descriptor_sets(ctx, pipeline, 1);

    vk_op_inkling2_relbias_push_constants pc = {
        n_kv, n_rows, n_tok, n_head,
        heads_per_block, overlap ? 0u : 1u,
        tab_off, s_off, pos_off, mask_off, dst_off,
        tab_s1, tab_s2,
        static_cast<uint32_t>(pos->nb[1] / sizeof(int32_t)),
        static_cast<uint32_t>(mask->nb[1] / ggml_type_size(mask->type)),
    };
    ggml_vk_dispatch_pipeline(ctx, subctx, pipeline,
                              { tab_buf, s_buf, pos_buf, mask_buf, dst_buf },
                              pc, { n_kv, n_tok, n_head_blocks });
}

// ---------------------------------------------------------------------------------------------------------------------
// MOE_SUM: out[i0, t] = sum_{e=0..n_used-1} ((mmid[i0, e, t] * scale[ids[e, t]]) * w[e, t])

static bool ggml_vk_inkling2_match_moe_sum(const ggml_cgraph * cgraph, int i,
                                           ggml_vk_inkling2_args & args, bool check_data) {
    const ggml_tensor * first = cgraph->nodes[i];
    const bool has_scale = first->op == GGML_OP_REPEAT;
    if (!has_scale && first->op != GGML_OP_MUL) {
        return false;
    }

    const int head_nodes = has_scale ? 4 : 1; // [REPEAT, GET_ROWS, MUL(s),] MUL(w)
    if (i + head_nodes + 3 > cgraph->n_nodes) {
        return false;
    }

    ggml_tensor * const * nodes = cgraph->nodes + i;

    const ggml_tensor * scale   = nullptr;
    const ggml_tensor * ids     = nullptr;
    const ggml_tensor * mmid    = nullptr;
    const ggml_tensor * mul_w   = nullptr;
    const ggml_tensor * weights = nullptr;

    if (has_scale) {
        const ggml_tensor * repeat   = nodes[0];
        const ggml_tensor * get_rows = nodes[1];
        const ggml_tensor * mul_s    = nodes[2];
        mul_w                        = nodes[3];

        if (get_rows->op != GGML_OP_GET_ROWS || mul_s->op != GGML_OP_MUL || mul_w->op != GGML_OP_MUL) {
            return false;
        }
        if (get_rows->src[0] != repeat || mul_s->src[1] != get_rows || mul_w->src[0] != mul_s) {
            return false;
        }
        scale   = repeat->src[0];
        ids     = get_rows->src[1];
        mmid    = mul_s->src[0];
        weights = mul_w->src[1];

        if (!scale || !ids || !mmid || !weights) {
            return false;
        }
        if (scale->type != GGML_TYPE_F32 || !ggml_is_contiguous(scale) ||
            scale->ne[0] != 1 || scale->ne[2] != 1 || scale->ne[3] != 1 ||
            repeat->ne[0] != 1 || repeat->ne[1] != scale->ne[1] || repeat->ne[3] != 1 ||
            ids->type != GGML_TYPE_I32 || ids->nb[0] != sizeof(int32_t) ||
            (ids->nb[1] % sizeof(int32_t)) != 0 || (ids->view_offs % sizeof(int32_t)) != 0 ||
            ids->ne[2] != 1 || ids->ne[3] != 1 ||
            ids->ne[1] != repeat->ne[2]) {
            return false;
        }
    } else {
        mul_w   = nodes[0];
        mmid    = mul_w->src[0];
        weights = mul_w->src[1];
        if (!mmid || !weights) {
            return false;
        }
        // In decode (n_tok <= mul_mat_vec_max_cols), MUL_MAT_ID_MUL already fuses this MUL into the vec kernel.
        if (mmid->ne[2] <= mul_mat_vec_max_cols) {
            return false;
        }
    }

    const int64_t n_embd = mmid->ne[0];
    const int64_t n_used = mmid->ne[1];
    const int64_t n_tok  = mmid->ne[2];

    if (n_used < 2 || n_used > 16 || n_embd < 1 || n_tok < 1 || n_tok > 65535 ||
        n_embd > UINT32_MAX || mmid->ne[3] != 1) {
        return false;
    }
    if (has_scale && (ids->ne[0] != n_used || ids->ne[1] != n_tok || scale->ne[1] < 1 || scale->ne[1] > UINT32_MAX)) {
        return false;
    }
    if (mmid->type != GGML_TYPE_F32 || mmid->nb[0] != sizeof(float) ||
        (mmid->nb[1] % sizeof(float)) != 0 || (mmid->nb[2] % sizeof(float)) != 0 ||
        (mmid->view_offs % sizeof(float)) != 0 ||
        weights->type != GGML_TYPE_F32 || weights->nb[0] != sizeof(float) ||
        (weights->nb[1] % sizeof(float)) != 0 || (weights->nb[2] % sizeof(float)) != 0 ||
        (weights->view_offs % sizeof(float)) != 0 ||
        weights->ne[0] != 1 || weights->ne[1] != n_used || weights->ne[2] != n_tok || weights->ne[3] != 1 ||
        mul_w->type != GGML_TYPE_F32 || mul_w->nb[0] != sizeof(float) ||
        mul_w->ne[0] != n_embd || mul_w->ne[1] != n_used || mul_w->ne[2] != n_tok || mul_w->ne[3] != 1) {
        return false;
    }

    const int total_nodes = head_nodes + static_cast<int>(2 * n_used - 1);
    if (total_nodes > 36 || i + total_nodes > cgraph->n_nodes) {
        return false;
    }

    const int view_start = head_nodes;
    const int add_start  = head_nodes + static_cast<int>(n_used);

    for (int64_t e = 0; e < n_used; ++e) {
        const ggml_tensor * v = nodes[view_start + e];
        if (v->op != GGML_OP_VIEW || v->src[0] != mul_w ||
            v->type != GGML_TYPE_F32 || v->nb[0] != sizeof(float) ||
            v->ne[0] != n_embd || v->ne[1] != n_tok || v->ne[2] != 1 || v->ne[3] != 1 ||
            v->nb[1] != mul_w->nb[2] || v->view_offs != static_cast<size_t>(e) * mul_w->nb[1]) {
            return false;
        }
    }

    for (int64_t e = 0; e < n_used - 1; ++e) {
        const ggml_tensor * add = nodes[add_start + e];
        const ggml_tensor * lhs = (e == 0) ? nodes[view_start] : nodes[add_start + e - 1];
        const ggml_tensor * rhs = nodes[view_start + e + 1];
        if (add->op != GGML_OP_ADD || add->src[0] != lhs || add->src[1] != rhs) {
            return false;
        }
    }

    ggml_tensor * dst = nodes[total_nodes - 1];
    if (dst->type != GGML_TYPE_F32 || dst->nb[0] != sizeof(float) ||
        (dst->nb[1] % sizeof(float)) != 0 || (dst->view_offs % sizeof(float)) != 0 ||
        dst->ne[0] != n_embd || dst->ne[1] != n_tok || dst->ne[2] != 1 || dst->ne[3] != 1) {
        return false;
    }

    int     idxs[36];
    ggml_op ops[36];
    for (int k = 0; k < total_nodes; ++k) {
        idxs[k] = i + k;
        ops[k]  = nodes[k]->op;
    }
    const int out_idx = i + total_nodes - 1;
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, total_nodes, ops, &out_idx, 1)) {
        return false;
    }

    if (!ggml_vk_inkling2_outside(cgraph, i, total_nodes, { mmid, scale, ids, weights })) {
        return false;
    }

    if (check_data) {
        if (ggml_vk_tensors_overlap(dst, mmid, false) ||
            ggml_vk_tensors_overlap(dst, weights, false) ||
            (has_scale && (ggml_vk_tensors_overlap(dst, scale, false) ||
                           ggml_vk_tensors_overlap(dst, ids, false)))) {
            return false;
        }
    }

    args.type       = GGML_VK_INKLING2_MOE_SUM;
    args.n_nodes    = total_nodes;
    args.write_mask = 1ULL << (total_nodes - 1);
    args.dst        = dst;
    args.src[0]     = mmid;
    args.src[1]     = scale;
    args.src[2]     = ids;
    args.src[3]     = weights;
    return true;
}

static void ggml_vk_inkling2_moe_sum(ggml_backend_vk_context * ctx, vk_context & subctx,
                                     const ggml_vk_inkling2_args & args) {
    const ggml_tensor * mmid    = args.src[0];
    const ggml_tensor * scale   = args.src[1];
    const ggml_tensor * ids     = args.src[2];
    const ggml_tensor * weights = args.src[3];
    ggml_tensor       * dst     = args.dst;
    const bool          has_scale = (scale != nullptr);

    uint32_t x_off = 0, s_off = 0, ids_off = 0, w_off = 0, dst_off = 0;
    vk_subbuffer x_buf   = ggml_vk_inkling2_subbuf(ctx, mmid,    x_off);
    vk_subbuffer s_buf   = has_scale ? ggml_vk_inkling2_subbuf(ctx, scale, s_off) : x_buf;
    vk_subbuffer ids_buf = has_scale ? ggml_vk_inkling2_subbuf(ctx, ids, ids_off) : x_buf;
    vk_subbuffer w_buf   = ggml_vk_inkling2_subbuf(ctx, weights, w_off);
    vk_subbuffer dst_buf = ggml_vk_inkling2_subbuf(ctx, dst,     dst_off);

    vk_pipeline & pipeline = ctx->device->pipeline_inkling2_moe_sum_f32;
    ggml_pipeline_request_descriptor_sets(ctx, pipeline, 1);

    const uint32_t n_embd   = static_cast<uint32_t>(mmid->ne[0]);
    const uint32_t n_used   = static_cast<uint32_t>(mmid->ne[1]);
    const uint32_t n_tok    = static_cast<uint32_t>(mmid->ne[2]);
    const uint32_t n_expert = has_scale ? static_cast<uint32_t>(scale->ne[1]) : 0u;

    vk_op_inkling2_moe_sum_push_constants pc = {
        n_embd,
        n_used,
        n_tok,
        n_expert,
        has_scale ? 1u : 0u,
        x_off,
        s_off,
        ids_off,
        w_off,
        dst_off,
        static_cast<uint32_t>(mmid->nb[1] / sizeof(float)),
        static_cast<uint32_t>(mmid->nb[2] / sizeof(float)),
        has_scale ? static_cast<uint32_t>(ids->nb[1] / sizeof(int32_t)) : 0u,
        static_cast<uint32_t>(weights->nb[1] / sizeof(float)),
        static_cast<uint32_t>(weights->nb[2] / sizeof(float)),
        static_cast<uint32_t>(dst->nb[1] / sizeof(float)),
    };
    ggml_vk_dispatch_pipeline(ctx, subctx, pipeline,
                              { x_buf, s_buf, ids_buf, w_buf, dst_buf },
                              pc, { n_embd, n_tok, 1u });
}

// ---------------------------------------------------------------------------------------------------------------------

static bool ggml_vk_inkling2_match(const ggml_cgraph * cgraph, int i,
                                   ggml_vk_inkling2_args & args, bool check_data) {
    args = {};
    switch (cgraph->nodes[i]->op) {
        case GGML_OP_MUL:
            return ggml_vk_inkling2_match_clip(cgraph, i, args, check_data) ||
                   ggml_vk_inkling2_match_situ(cgraph, i, args, check_data) ||
                   ggml_vk_inkling2_match_moe_sum(cgraph, i, args, check_data);
        case GGML_OP_SQR:
            return ggml_vk_inkling2_match_clip(cgraph, i, args, check_data);
        case GGML_OP_SSM_CONV:
            return ggml_vk_inkling2_match_conv(cgraph, i, args, check_data);
        case GGML_OP_REPEAT:
            return ggml_vk_inkling2_match_situ(cgraph, i, args, check_data) ||
                   ggml_vk_inkling2_match_moe_sum(cgraph, i, args, check_data);
        case GGML_OP_CONCAT:
            return ggml_vk_inkling2_match_conv_state(cgraph, i, args, check_data) ||
                   ggml_vk_inkling2_match_conv_dyn(cgraph, i, args, check_data);
        case GGML_OP_RMS_NORM:
            return ggml_vk_inkling2_match_mix(cgraph, i, args, check_data) ||
                   ggml_vk_inkling2_match_ctrl_down(cgraph, i, args, check_data) ||
                   ggml_vk_inkling2_match_ctrl_norm(cgraph, i, args, check_data);
        case GGML_OP_MUL_MAT:
            return ggml_vk_inkling2_match_ctrl_out(cgraph, i, args, check_data);
        case GGML_OP_UNARY:
            return ggml_vk_inkling2_match_ctrl_tail(cgraph, i, args, check_data);
        case GGML_OP_SUB:
            return ggml_vk_inkling2_match_relbias(cgraph, i, args, check_data);
        default:
            return false;
    }
}

static void ggml_vk_inkling2_dispatch(ggml_backend_vk_context * ctx, vk_context & subctx) {
    switch (ctx->fused_inkling2.type) {
        case GGML_VK_INKLING2_CLIP:
            ggml_vk_inkling2_clip(ctx, subctx, ctx->fused_inkling2);
            break;
        case GGML_VK_INKLING2_SITU:
            ggml_vk_inkling2_situ(ctx, subctx, ctx->fused_inkling2);
            break;
        case GGML_VK_INKLING2_CONV:
            ggml_vk_inkling2_conv(ctx, subctx, ctx->fused_inkling2);
            break;
        case GGML_VK_INKLING2_CONV_STATE:
            ggml_vk_inkling2_conv_state(ctx, subctx, ctx->fused_inkling2);
            break;
        case GGML_VK_INKLING2_CONV_DYN:
            ggml_vk_inkling2_conv_dyn(ctx, subctx, ctx->fused_inkling2);
            break;
        case GGML_VK_INKLING2_MIX:
            ggml_vk_inkling2_mix(ctx, subctx, ctx->fused_inkling2);
            break;
        case GGML_VK_INKLING2_CTRL_DOWN:
            ggml_vk_inkling2_ctrl_down(ctx, subctx, ctx->fused_inkling2);
            break;
        case GGML_VK_INKLING2_CTRL_OUT:
            ggml_vk_inkling2_ctrl_out(ctx, subctx, ctx->fused_inkling2);
            break;
        case GGML_VK_INKLING2_CTRL_NORM:
            ggml_vk_inkling2_ctrl_norm(ctx, subctx, ctx->fused_inkling2);
            break;
        case GGML_VK_INKLING2_CTRL_TAIL:
            ggml_vk_inkling2_ctrl_tail(ctx, subctx, ctx->fused_inkling2);
            break;
        case GGML_VK_INKLING2_RELBIAS:
            ggml_vk_inkling2_relbias(ctx, subctx, ctx->fused_inkling2);
            break;
        case GGML_VK_INKLING2_RELBIAS_FA: {
            ggml_tensor * fa = ctx->fused_inkling2.dst;
            vk_fa_relbias_params rb = {
                ctx->fused_inkling2.src[0],
                ctx->fused_inkling2.src[1],
                ctx->fused_inkling2.src[2],
            };
            ggml_vk_flash_attn(ctx, subctx, fa->src[0], fa->src[1], fa->src[2], ctx->fused_inkling2.src[3], fa->src[4], fa, &rb);
            break;
        }
        case GGML_VK_INKLING2_MOE_SUM:
            ggml_vk_inkling2_moe_sum(ctx, subctx, ctx->fused_inkling2);
            break;
        default:
            GGML_ABORT("unknown inkling2 fused op");
    }
}
