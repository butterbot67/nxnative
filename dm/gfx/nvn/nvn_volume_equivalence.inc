// Diagnostic only. Compare canonical compressed output within a single volume.
// Retain coordinates and hashes, never a second full representation of the volume.
typedef struct {
    uint64_t hash;
    size_t representative, members, unchanged, next, bytes;
} volume_tile_group;

static uint64_t volume_tile_hash(const uint8_t *data) {
    uint64_t hash = 14695981039346656037ull;
    for (size_t i = 0; i < SP_TILE; i += sizeof(uint64_t)) {
        uint64_t word;
        memcpy(&word, data + i, sizeof word);
        hash = (hash ^ word) * 1099511628211ull;
    }
    return hash;
}

static size_t volume_oracle_tile(NvSparseVolume *v, const tex_t *t, const uintptr_t *physical,
                                 size_t index, uint8_t *out, size_t *width) {
    size_t x = index % v->nx, y = index / v->nx % v->ny, z = index / v->nx / v->ny;
    *width = MIN(v->pitch, v->row - x * v->pitch);
    size_t height = MIN(v->tile_rows, v->rows - y * v->tile_rows);
    memset(out, 0, SP_TILE);
    volume_tile_data(v, t, physical, x * v->pitch, y * v->tile_rows, z, *width, height, out);
    return height;
}

static void volume_equivalence(NvSparseVolume *v, const tex_t *t, const uintptr_t *physical,
                               const uint32_t *slots, const uint8_t *changed, BOOL retry,
                               uint64_t generation, uint64_t stamp, size_t occupied, size_t uploaded) {
    uint64_t started = bp_now(), signature_ns = 0, compare_ns = 0;
    size_t capacity = 1;
    while (capacity < 2 * occupied) capacity <<= 1;
    size_t *heads = calloc(capacity, sizeof *heads);
    volume_tile_group *groups = calloc(MAX(occupied, 1), sizeof *groups);
    uint64_t *signatures = calloc(v->count, sizeof *signatures);
    uint8_t *samples = malloc(2 * SP_TILE);
    if (!heads || !groups || !samples || !signatures) goto finish;
    size_t distinct = 0, largest = 0, dirty = 0, changed_signatures = 0, comparisons = 0;
    size_t cold_bytes = 0, update_tiles = 0, update_bytes = 0;
    for (size_t i = 0; i < v->count; i++) {
        if (!slots[i]) continue;
        uint64_t start = bp_now();
        size_t width, height = volume_oracle_tile(v, t, physical, i, samples, &width);
        uint64_t hash = volume_tile_hash(samples) ^ ((uint64_t)width << 32) ^ height;
        signatures[i] = hash;
        signature_ns += bp_now() - start;
        BOOL clean = v->slots[i] && !(changed[i] & 2) && !retry;
        dirty += !clean;
        if (v->slots[i] && v->tile_signatures && v->tile_signatures[i] != hash) changed_signatures++;
        size_t bucket = hash & (capacity - 1), group = heads[bucket];
        start = bp_now();
        for (; group; group = groups[group - 1].next) {
            volume_tile_group *g = &groups[group - 1];
            if (g->hash != hash) continue;
            size_t other_width, other_height = volume_oracle_tile(v, t, physical, g->representative,
                                                                  samples + SP_TILE, &other_width);
            comparisons++;
            if (width == other_width && height == other_height && !memcmp(samples, samples + SP_TILE, SP_TILE)) break;
        }
        compare_ns += bp_now() - start;
        if (!group) {
            group = ++distinct;
            groups[group - 1] = (volume_tile_group){hash, i, 0, 0, heads[bucket], width * height};
            heads[bucket] = group;
            cold_bytes += width * height;
        }
        volume_tile_group *g = &groups[group - 1];
        g->members++;
        g->unchanged += clean;
        largest = MAX(largest, g->members);
    }
    for (size_t i = 0; i < distinct; i++) {
        if (groups[i].unchanged) continue;
        update_tiles++;
        update_bytes += groups[i].bytes;
    }
    // Rereads must agree with the renderer's mapping and content epoch.
    if (nvn_sparse_since(t->pool, (uintptr_t)t->mem, t->L.size, generation, stamp)) {
        MLOG("sparse 3D equivalence ser=%llu gen=%llu discarded=concurrent_change", (unsigned long long)t->serial,
             (unsigned long long)generation);
        goto finish;
    }
    free(v->tile_signatures);
    v->tile_signatures = signatures;
    signatures = NULL;
    size_t slabs = (distinct + SP_HEAP_TILES - 1) / SP_HEAP_TILES;
    MLOG("sparse 3D equivalence frame=%llu ser=%llu gen=%llu stamp=%llu fmt=%#x occupied=%zu distinct=%zu largest_group=%zu unique_bytes=%zu packed_slab_bytes=%zu dirty=%zu changed_signatures=%zu actual_uploaded=%zu cold_unique_bytes=%zu update_unique_tiles=%zu update_unique_bytes=%zu exact_comparisons=%zu signature_ms=%.3f compare_ms=%.3f total_ms=%.3f",
         (unsigned long long)atomic_load(&g_cur_frame), (unsigned long long)t->serial,
         (unsigned long long)generation, (unsigned long long)stamp, t->d.format,
         occupied, distinct, largest, distinct * SP_TILE, slabs * SP_HEAP_TILES * SP_TILE,
         dirty, changed_signatures, uploaded, cold_bytes, update_tiles, update_bytes, comparisons,
         signature_ns / 1e6, compare_ns / 1e6, (bp_now() - started) / 1e6);
finish:
    free(heads); free(groups); free(signatures); free(samples);
}
