#pragma once

// Fused Inkling 2 glue op chains for the Vulkan backend.
// Included inside ggml-vulkan.cpp so it shares pipeline creation, dispatch and shader blobs directly.

static bool ggml_vk_inkling2_is_f32_rows(const ggml_tensor * t) {
    return t->type == GGML_TYPE_F32 && t->nb[0] == sizeof(float);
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

static const char * ggml_vk_inkling2_name(ggml_vk_inkling2_type type) {
    switch (type) {
        case GGML_VK_INKLING2_RELBIAS: return "INKLING2_RELBIAS";
        default:                       return nullptr;
    }
}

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

static bool ggml_vk_inkling2_match(const ggml_cgraph * cgraph, int i,
                                   ggml_vk_inkling2_args & args, bool check_data) {
    args = {};
    switch (cgraph->nodes[i]->op) {
        case GGML_OP_SUB:
            return ggml_vk_inkling2_match_relbias(cgraph, i, args, check_data);
        default:
            return false;
    }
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

    // If dst overlaps tab or s (e.g. without add_alloc_dep), copy (tab - s) into prealloc_x first.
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

static void ggml_vk_inkling2_dispatch(ggml_backend_vk_context * ctx, vk_context & subctx) {
    switch (ctx->fused_inkling2.type) {
        case GGML_VK_INKLING2_RELBIAS:
            ggml_vk_inkling2_relbias(ctx, subctx, ctx->fused_inkling2);
            break;
        default:
            GGML_ABORT("unknown inkling2 fused op");
    }
}
