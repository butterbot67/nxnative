// Experimental sampled BC volumes. Placement mappings are in tile coordinates,
// whereas the upload copies and guest GOB layout are in texel and block coordinates.
@interface NvSparseVolume : NSObject {
@public
    MTLSize tile;
    uint32_t row, rows, depth, nx, ny, pitch, tile_rows, columns, blocks_y;
    unsigned th, td;
    size_t pages, count;
    uint32_t *slots;
    uintptr_t *physical;
    uint64_t *tile_signatures;
    uint64_t serial, generation, stamp, submission, writes, shadow_writes;
    BOOL initialized;
}
@end

@implementation NvSparseVolume
- (void)dealloc {
    size_t retired = 0;
    pthread_mutex_lock(&g_sp_mu);
    for (size_t i = 0; slots && i < count; i++) {
        if (!slots[i]) continue;
        sp_release(slots[i] - 1);
        retired++;
    }
    pthread_mutex_unlock(&g_sp_mu);
    if (retired && nvn_mem_audit_on())
        MLOG("sparse 3D backing released ser=%llu retired_bytes=%zu completed_fence=%llu",
             (unsigned long long)serial, retired * SP_TILE, (unsigned long long)atomic_load(&g_done));
    free(slots);
    free(physical);
    free(tile_signatures);
}
@end

uint64_t nvn_sparse_shadow_writes(void);
static id<MTLTexture> g_volume_default;
static uint32_t g_volume_default_slot;
enum { VOLUME_STAGE_TILES = 128 };
static id<MTLBuffer> g_volume_stage[3];

static int volume_sparse_enabled(void) {
    static int enabled = -1;
    if (enabled < 0) { const char *e = getenv("DM_NVN_SPARSE_3D"); enabled = e && atoi(e); }
    return enabled;
}

// Keep one empty slab warm. A slab whose slots are all on the ready free
// list has no live mapping, no pinned default, and no in-flight retirement.
static void volume_trim_heaps(void) {
    @autoreleasepool {
        NSMutableArray *release = [NSMutableArray array];
        pthread_mutex_lock(&g_sp_mu);
        sp_reap();
        size_t heaps = g_sp_heaps.count;
        if (heaps > 1) {
            size_t *capacity = calloc(heaps, sizeof *capacity);
            if (!capacity) MDIE("sparse placement heap census allocation");
            for (size_t i = 0; i < g_sp_nfree; i++) capacity[g_sp_free[i] / SP_HEAP_TILES]++;
            BOOL warm = NO;
            for (size_t h = 0; h < heaps; h++) {
                if (capacity[h] != SP_HEAP_TILES) continue;
                if (!warm) { warm = YES; continue; }
                [release addObject:g_sp_heaps[h]];
                g_sp_heaps[h] = NSNull.null;
            }
            if (release.count) {
                size_t count = 0;
                for (size_t i = 0; i < g_sp_nfree; i++) {
                    uint32_t slot = g_sp_free[i];
                    if (g_sp_heaps[slot / SP_HEAP_TILES] != NSNull.null) g_sp_free[count++] = slot;
                }
                g_sp_nfree = count;
            }
            free(capacity);
        }
        pthread_mutex_unlock(&g_sp_mu);
        for (id<MTLHeap> heap in release) defer_obj_at(heap, 0, atomic_load(&g_done));
        if (release.count) MLOG("sparse heap trim returned %lu completed empty slabs", (unsigned long)release.count);
    }
}

static void volume_mapping(id<MTLTexture> tex, sp_ops *o) {
    if (!o->n) return;
    id<MTLHeap> heap = o->heap;
    o->heap = nil;
    MTL4UpdateSparseTextureMappingOperation *ops = o->op;
    size_t n = o->n;
    uint64_t serial = t_volume_upload ? t_volume_upload->serial : 0;
    uint64_t frame = serial ? t_volume_upload->frame : 0;
    rec_queue_block(^{
        uint64_t start = serial ? bp_now() : 0;
        [g_q4 updateTextureMappings:tex heap:heap operations:ops count:n];
        if (serial) MLOG("sparse 3D map submit frame=%llu ser=%llu operations=%zu api_ms=%.3f",
                         (unsigned long long)frame, (unsigned long long)serial, n, (bp_now() - start) / 1e6);
        free(ops);
    });
}

static MTL4UpdateSparseTextureMappingOperation volume_map_op(MTLOrigin at, uint32_t slot) {
    return (MTL4UpdateSparseTextureMappingOperation){
        slot == UINT32_MAX ? MTLSparseTextureMappingModeUnmap : MTLSparseTextureMappingModeMap,
        {at, {1, 1, 1}}, 0, 0, slot == UINT32_MAX ? 0 : slot % SP_HEAP_TILES
    };
}

static BOOL volume_default_make(MTLTextureDescriptor *d, MTLSize tile) {
    if (g_volume_default) return YES;
    MTLTextureDescriptor *single = [d copy];
    single.width = tile.width; single.height = tile.height; single.depth = 1;
    id<MTLTexture> tex = [g_dev newTextureWithDescriptor:single];
    id<MTLBuffer> zero = [g_dev newBufferWithLength:SP_TILE options:MTLResourceStorageModeShared];
    if (!tex || !zero) return NO;
    memset(zero.contents, 0, SP_TILE);
    pthread_mutex_lock(&g_sp_mu);
    BOOL ok = sp_slot(&g_volume_default_slot);
    sp_ops map = {0};
    if (ok) {
        map.heap = g_sp_heaps[g_volume_default_slot / SP_HEAP_TILES];
        sp_op(&map, volume_map_op(MTLOriginMake(0, 0, 0), g_volume_default_slot));
    }
    pthread_mutex_unlock(&g_sp_mu);
    if (!ok) return NO;
    up_flush();
    res_add(tex); res_add(zero); res_commit();
    volume_mapping(tex, &map);
    up_begin();
    [g_up_keep addObject:zero];
    up_blit_add_at(zero, 0, tile.width / 4 * 8, SP_TILE, tile, tex, 0, 0, MTLOriginMake(0, 0, 0));
    up_flush();
    rec_publish();
    up_wait_zero(&g_up_pending, WS_UPALLOC);
    if (up_lost_take(tex)) {
        defer_obj_release(tex);
        pthread_mutex_lock(&g_sp_mu);
        sp_release(g_volume_default_slot);
        pthread_mutex_unlock(&g_sp_mu);
        return NO;
    }
    g_volume_default = tex;
    return YES;
}

static __thread uint64_t t_volume_write;
static void volume_require_read_only(const tex_t *t) {
    if (!volume_sparse_enabled() || !t) return;
    id object = tex_get(t->serial);
    if ([object isKindOfClass:[NvPkg class]]
        && objc_getAssociatedObject(((NvPkg *)object)->tex, &volume_sparse_key))
        MDIE("experimental sparse 3D texture serial %llu was used as a GPU copy destination", (unsigned long long)t->serial);
}

static size_t volume_gob(NvSparseVolume *v, size_t x, size_t y, size_t z);

static NvSparseVolume *volume_sparse_fallback(const tex_t *t, const char *reason) {
    MLOG("sparse 3D dense fallback ser=%llu size=%ux%ux%u fmt=%#x flags=%#x levels=%u reason=%s",
         (unsigned long long)t->serial, t->d.width, t->d.height, t->d.depth, t->d.format,
         t->d.flags, t->d.levels, reason);
    return nil;
}

static NvSparseVolume *volume_sparse_make(const tex_t *t, id<MTLTexture> __strong *made) {
    if (!volume_sparse_enabled() || t->d.target != NVN_TEXTURE_TARGET_3D
        || !(t->d.flags & NVN_TEXTURE_FLAGS_SPARSE) || t->L.size < SP_MIN) return nil;
    const char *general = getenv("DM_NVN_SPARSE_3D_GENERAL");
    if ((!general || !atoi(general)) && (t->d.width != 1664 || t->d.height != 448 || t->d.depth != 1344))
        return volume_sparse_fallback(t, "generalized eligibility disabled");
    if (t_volume_write == t->serial || (t->d.flags & (NVN_TEXTURE_FLAGS_IMAGE | NVN_TEXTURE_FLAGS_COMPRESSIBLE)))
        return volume_sparse_fallback(t, "GPU write usage");
    if (!t->pool || !nvn_sparse_pool(t->pool) || !t->mem || ((uintptr_t)t->mem & 511))
        return volume_sparse_fallback(t, "guest storage is not a GOB-aligned sparse pool");
    if (t->d.levels != 1 || t->d.samples > 1 || !t->d.width || !t->d.height || !t->d.depth)
        return volume_sparse_fallback(t, "requires positive single-mip single-sample dimensions");
    if (MAX(MAX(t->d.width, t->d.height), t->d.depth) > 2048)
        return volume_sparse_fallback(t, "exceeds Metal 3D dimension limit");
    if (t->d.width % 4 || t->d.height % 4)
        return volume_sparse_fallback(t, "partial BC blocks at the texture edge are unvalidated");
    if (t->d.format != 0x42 && t->d.format != 0x50)
        return volume_sparse_fallback(t, "compressed format lacks sparse sampling equivalence validation");
    if (![g_dev supportsFamily:MTLGPUFamilyApple7] || !g_dev.supportsBCTextureCompression)
        return volume_sparse_fallback(t, "device lacks required Apple GPU family or BC compression");
    MTLTextureDescriptor *d = tex_desc(t, 1);
    MTLPixelFormat expected = t->d.format == 0x42 ? MTLPixelFormatBC1_RGBA : MTLPixelFormatBC6H_RGBUfloat;
    if (!d || d.textureType != MTLTextureType3D || d.pixelFormat != expected
        || !(d.usage & MTLTextureUsageShaderRead)
        || (d.usage & (MTLTextureUsageShaderWrite | MTLTextureUsageRenderTarget)))
        return volume_sparse_fallback(t, "Metal descriptor is incompatible with sampled BC backing");
    NvSparseVolume *v = [NvSparseVolume new];
    v->serial = t->serial;
    uint32_t bpb;
    uint64_t base;
    if (nvn_deswizzle_geom(&t->d, 0, 0, &v->row, &v->rows, &v->depth, &base, &v->th, &v->td, &bpb)
        || base || v->th > 7 || v->td > 7)
        return volume_sparse_fallback(t, "unsupported level-zero block-linear guest layout");
    v->tile = [g_dev sparseTileSizeWithTextureType:d.textureType pixelFormat:d.pixelFormat
                                     sampleCount:1 sparsePageSize:MTLSparsePageSize64];
    // Preserve the verified 64 KiB shape for the converter and shared zero tile.
    v->pitch = (uint32_t)v->tile.width / 4 * bpb;
    v->tile_rows = (uint32_t)v->tile.height / 4;
    if (v->tile.depth != 1 || v->tile.width % 4 || v->tile.height % 4 || v->pitch != 1024 || v->tile_rows != 64)
        return volume_sparse_fallback(t, "unsupported Metal tile geometry");
    v->nx = (v->row + v->pitch - 1) / v->pitch;
    v->ny = (v->rows + v->tile_rows - 1) / v->tile_rows;
    v->columns = MAX(nvn_tex_level_gobs(&t->d, 0), (v->row + 63) / 64);
    v->blocks_y = (v->rows + (8u << v->th) - 1) >> (3 + v->th);
    size_t last_gob = volume_gob(v, (v->row - 1) / 64, (v->rows - 1) / 8, v->depth - 1);
    if (last_gob > t->L.size - 512)
        return volume_sparse_fallback(t, "visible guest GOBs exceed texture storage");
    v->pages = sp_pages_n((uintptr_t)t->mem, t->L.size);
    v->count = (size_t)v->nx * v->ny * v->depth;
    v->slots = calloc(v->count, sizeof *v->slots);
    v->physical = calloc(v->pages, sizeof *v->physical);
    if (!v->slots || !v->physical) return volume_sparse_fallback(t, "CPU residency metadata allocation failed");
    d.placementSparsePageSize = MTLSparsePageSize64;
    d.allowGPUOptimizedContents = NO;
    d.usage |= MTLTextureUsagePixelFormatView;
    id<MTLTexture> tex = [g_dev newTextureWithDescriptor:d];
    if (!tex || !tex.isSparse) return volume_sparse_fallback(t, "Metal rejected the placement texture");
    if (tex.firstMipmapInTail == 0) return volume_sparse_fallback(t, "level zero is in the Metal mip tail");
    if (t->d.format == 0x42 && !volume_default_make(d, v->tile))
        return volume_sparse_fallback(t, "immutable BC1 default initialization failed");
    MLOG("sparse 3D accepted ser=%llu size=%ux%ux%u fmt=%#x tile=%lux%lux%lu guest_row=%u gob_columns=%u gob_height=%u gob_depth=%u",
         (unsigned long long)t->serial, t->d.width, t->d.height, t->d.depth, t->d.format,
         (unsigned long)v->tile.width, (unsigned long)v->tile.height, (unsigned long)v->tile.depth,
         v->row, v->columns, 1u << v->th, 1u << v->td);
    audit_backing(tex, t->serial, @"sparse-3d");
    *made = tex;
    objc_setAssociatedObject(tex, &volume_sparse_key, v, OBJC_ASSOCIATION_RETAIN_NONATOMIC);
    res_add(tex);
    return v;
}

static size_t volume_gob(NvSparseVolume *v, size_t x, size_t y, size_t z) {
    size_t bh = (size_t)1 << v->th, bd = (size_t)1 << v->td;
    size_t block = ((z >> v->td) * v->blocks_y + (y >> v->th)) * v->columns + x;
    return (block * bh * bd + (z & (bd - 1)) * bh + (y & (bh - 1))) * 512;
}

// Read only GOBs contributing to this tile. Sparse copy resolves shadow pages
// under the guest page table lock, as on the dense CPU upload fallback.
static size_t volume_tile_data(NvSparseVolume *v, const tex_t *t, const uintptr_t *physical,
                               size_t x0, size_t y0, size_t z, size_t width, size_t height, uint8_t *dst) {
    uintptr_t va = (uintptr_t)t->mem;
    int gob2 = nvn_gob_order(&t->d);
    uint8_t gob[512];
    size_t read = 0;
    for (size_t y = 0; y < height; y += 8) {
        for (size_t x = 0; x < width; x += 64) {
            size_t off = volume_gob(v, (x0 + x) / 64, (y0 + y) / 8, z);
            if (physical[((va & 4095) + off) >> 12])
                read += sizeof gob - nvn_sparse_copy(t->pool, gob, va + off, sizeof gob);
            else
                memset(gob, 0, sizeof gob);
            for (size_t r = 0; r < MIN(8, height - y); r++) {
                for (size_t b = 0; b < MIN(64, width - x); b += 16) {
                    size_t k = (b >> 5) * 256 + (r & 1) * 16;
                    k += gob2 ? (r >> 2) * 128 + (b & 16) * 4 + ((r & 2) << 4)
                              : (r >> 1) * 64 + (b & 16) * 2;
                    memcpy(dst + (y + r) * v->pitch + x + b, gob + k, MIN(16, width - x - b));
                }
            }
        }
    }
    return read;
}

#include "nvn_volume_equivalence.inc"

static BOOL volume_diagnostic(const char *name) {
    const char *value = getenv(name);
    return value && atoi(value);
}

static BOOL volume_sparse_sync(NvSparseVolume *v, const tex_t *t, id<MTLTexture> tex) {
    uint64_t writes = nvn_dirty_sparse_writes(), shadow = nvn_sparse_shadow_writes(), gen = nvn_sparse_gen();
    BOOL retry = atomic_load(&g_up_lost_n) && up_lost_take(tex);
    if (v->initialized && v->generation == gen && v->writes == writes && v->shadow_writes == shadow && !retry) return YES;
    uintptr_t va = (uintptr_t)t->mem;
    uint64_t started = bp_now();
    if (v->initialized && !retry && !nvn_sparse_since(t->pool, va, t->L.size, v->generation, v->stamp)) {
        v->generation = gen; v->writes = writes; v->shadow_writes = shadow;
        return YES;
    }
    static int profile = -1, estimate = -1;
    if (profile < 0) profile = volume_diagnostic("DM_NVN_SPARSE_3D_PROFILE");
    if (estimate < 0) estimate = volume_diagnostic("DM_NVN_SPARSE_3D_EQUIVALENCE");
    uint64_t phase = bp_now(), conversion_ns = 0, begin_ns = 0, blit_ns = 0, flush_ns = 0;
    tex_cpu_wait(t);
    uint64_t source_ns = bp_now() - phase;
    phase = bp_now();
    uint64_t stamp = nvn_dirty_now(), generation;
    uintptr_t *physical = calloc(v->pages, sizeof *physical);
    uint8_t *written = calloc(v->pages, 1), *changed = calloc(v->count, 1);
    uint32_t *slots = calloc(v->count, sizeof *slots);
    if (!physical || !written || !changed || !slots) MDIE("sparse volume snapshot allocation");
    BOOL ok = nvn_sparse_page_snapshot(t->pool, va & ~(uintptr_t)4095, v->pages, v->stamp, v->generation,
                                       physical, written, &generation);
    size_t occupied = 0, added = 0, removed = 0, uploaded = 0, defaults = 0;
    uint64_t bytes = 0, guest_read = 0;
    uint64_t snapshot_ns = bp_now() - phase;
    volume_upload_trace trace = {.serial = t->serial, .frame = atomic_load(&g_cur_frame)};
    if (!ok) goto finish;
    phase = bp_now();
    for (size_t z = 0; z < v->depth; z++) {
        for (size_t y = 0; y < (v->rows + 7) / 8; y++) {
            for (size_t x = 0; x < (v->row + 63) / 64; x++) {
                size_t page = ((va & 4095) + volume_gob(v, x, y, z)) >> 12;
                if (page >= v->pages) { ok = NO; goto finish; }
                size_t i = (z * v->ny + y * 8 / v->tile_rows) * v->nx + x * 64 / v->pitch;
                if (physical[page]) changed[i] |= 1;
                if (physical[page] != v->physical[page] || written[page]) changed[i] |= 2;
            }
        }
    }
    uint64_t coverage_ns = bp_now() - phase;
    phase = bp_now();
    if (profile) t_volume_upload = &trace;
    // Reserve all unique slots before mutating any texture mapping. A failed
    // admission leaves the previous texture intact and avoids partial publication.
    pthread_mutex_lock(&g_sp_mu);
    for (size_t i = 0; i < v->count; i++) {
        if (!(changed[i] & 1)) continue;
        occupied++;
        if (v->slots[i]) slots[i] = v->slots[i];
        else {
            uint32_t slot;
            if (!sp_slot(&slot)) { ok = NO; break; }
            slots[i] = slot + 1;
            added++;
        }
    }
    if (!ok) {
        for (size_t i = 0; i < v->count; i++) if (slots[i] && !v->slots[i]) sp_release(slots[i] - 1);
        pthread_mutex_unlock(&g_sp_mu);
        goto finish;
    }
    uint64_t slot_ns = bp_now() - phase;
    phase = bp_now();
    size_t heaps = g_sp_heaps.count;
    sp_ops *ops = calloc(heaps + 1, sizeof *ops);
    if (!ops) MDIE("sparse volume mapping allocation");
    for (size_t i = 0; i < v->count; i++) {
        if (slots[i] == v->slots[i] && (slots[i] || v->initialized)) continue;
        MTLOrigin at = MTLOriginMake(i % v->nx, i / v->nx % v->ny, i / v->nx / v->ny);
        if (v->slots[i]) { sp_release(v->slots[i] - 1); removed++; }
        uint32_t slot = slots[i] ? slots[i] - 1 : t->d.format == 0x42 ? g_volume_default_slot : UINT32_MAX;
        if (v->initialized && (v->slots[i] || t->d.format == 0x42))
            sp_op(&ops[heaps], volume_map_op(at, UINT32_MAX));
        if (slot == UINT32_MAX) continue;
        size_t hi = slot == UINT32_MAX ? heaps : slot / SP_HEAP_TILES;
        if (hi < heaps) ops[hi].heap = g_sp_heaps[hi];
        sp_op(&ops[hi], volume_map_op(at, slot));
    }
    size_t retired = g_sp_nlate, free_tiles = g_sp_nfree;
    uint64_t heap_bytes = 0, heap_allocated = 0;
    for (id entry in g_sp_heaps) {
        if (entry == NSNull.null) continue;
        id<MTLHeap> heap = entry;
        heap_bytes += heap.size;
        heap_allocated += heap.allocatedSize;
    }
    pthread_mutex_unlock(&g_sp_mu);
    uint64_t mapping_build_ns = bp_now() - phase;
    t_volume_upload = NULL;
    up_flush();   // This may be a prior texture's batch.
    if (profile) t_volume_upload = &trace;
    phase = bp_now();
    res_commit();
    trace.residency_ns += bp_now() - phase;
    phase = bp_now();
    volume_mapping(tex, &ops[heaps]);
    for (size_t h = 0; h < heaps; h++) volume_mapping(tex, &ops[h]);
    free(ops);

    uint64_t mapping_record_ns = bp_now() - phase;
    phase = bp_now();
    nvn_sparse_protect_tile(t->pool, va, t->L.size);
    uint64_t protect_ns = bp_now() - phase;
    for (size_t i = 0; i < v->count; i++) {
        if (!slots[i]) { defaults += t->d.format == 0x42; continue; }
        if (v->slots[i] && !(changed[i] & 2) && !retry) continue;
        size_t x = i % v->nx, y = i / v->nx % v->ny, z = i / v->nx / v->ny;
        size_t offset = uploaded % VOLUME_STAGE_TILES * SP_TILE;
        if (profile) phase = bp_now();
        if (!offset) up_begin();
        __strong id<MTLBuffer> *stage = &g_volume_stage[g_up_cur_slot];
        if (!*stage) {
            *stage = [g_dev newBufferWithLength:VOLUME_STAGE_TILES * SP_TILE
                                         options:MTLResourceStorageModeShared | MTLResourceCPUCacheModeWriteCombined];
            if (!*stage) MDIE("sparse volume staging allocation");
            res_add(*stage);
        }
        if (profile) { begin_ns += bp_now() - phase; phase = bp_now(); }
        size_t width = MIN(v->pitch, v->row - x * v->pitch), height = MIN(v->tile_rows, v->rows - y * v->tile_rows);
        guest_read += volume_tile_data(v, t, physical, x * v->pitch, y * v->tile_rows, z, width, height,
                         (uint8_t *)(*stage).contents + offset);
        if (profile) { conversion_ns += bp_now() - phase; phase = bp_now(); }
        MTLOrigin origin = MTLOriginMake(x * v->tile.width, y * v->tile.height, z);
        MTLSize size = MTLSizeMake(MIN(v->tile.width, t->d.width - origin.x),
                                  MIN(v->tile.height, t->d.height - origin.y), 1);
        up_blit_add_at(*stage, offset, v->pitch, SP_TILE, size, tex, 0, 0, origin);
        bytes += width * height;
        if (profile) blit_ns += bp_now() - phase;
        if (++uploaded % VOLUME_STAGE_TILES == 0) {
            if (profile) phase = bp_now();
            up_flush();
            if (profile) flush_ns += bp_now() - phase;
        }
    }
    if (profile) phase = bp_now();
    up_flush();
    if (profile) flush_ns += bp_now() - phase;
    t_volume_upload = NULL;
    uint64_t wall_ns = bp_now() - started;
    if (uploaded) { atomic_fetch_add(&g_upload_ns, wall_ns); g_up_total_ns += wall_ns; }
    if (profile)
        MLOG("sparse 3D profile frame=%llu ser=%llu wall_ms=%.3f source_wait_ms=%.3f snapshot_ms=%.3f coverage_ms=%.3f slots_ms=%.3f heap_in_slots_ms=%.3f map_build_ms=%.3f map_record_ms=%.3f protect_ms=%.3f stage_ms=%.3f slot_wait_in_stage_ms=%.3f convert_ms=%.3f blit_record_ms=%.3f flush_ms=%.3f residency_nested_ms=%.3f upload_commit_nested_ms=%.3f publish_nested_ms=%.3f",
             (unsigned long long)trace.frame, (unsigned long long)trace.serial,
             wall_ns / 1e6, source_ns / 1e6, snapshot_ns / 1e6, coverage_ns / 1e6, slot_ns / 1e6,
             trace.heap_ns / 1e6, mapping_build_ns / 1e6, mapping_record_ns / 1e6, protect_ns / 1e6,
             begin_ns / 1e6, trace.slot_wait_ns / 1e6, conversion_ns / 1e6, blit_ns / 1e6, flush_ns / 1e6,
             trace.residency_ns / 1e6, trace.record_ns / 1e6, trace.publish_ns / 1e6);
    if (estimate && occupied) volume_equivalence(v, t, physical, slots, changed, retry, generation, stamp, occupied, uploaded);
    memcpy(v->slots, slots, v->count * sizeof *slots);
    memcpy(v->physical, physical, v->pages * sizeof *physical);
    g_bp_up_bytes += bytes;
    size_t staging_bytes = 0;
    for (unsigned i = 0; i < 3; i++) staging_bytes += g_volume_stage[i].length;
    MLOG("sparse 3D frame=%llu ser=%llu gen=%llu fmt=%#x cold=%d occupied=%zu/%zu added=%zu removed=%zu uploaded=%zu upload_bytes=%llu guest_read=%llu default_mappings=%zu default_bytes=%u occupied_bytes=%zu descriptor_bytes=%lu heap_bytes=%llu heap_allocated=%llu retired_bytes=%zu reusable_bytes=%zu staging_capacity=%zu staging_budget=%u cpu_wall_ms=%.2f metal_total=%lu",
         (unsigned long long)atomic_load(&g_cur_frame), (unsigned long long)t->serial, (unsigned long long)generation,
         t->d.format, !v->initialized, occupied, v->count, added, removed, uploaded, (unsigned long long)bytes, (unsigned long long)guest_read,
         defaults, defaults ? SP_TILE : 0, occupied * SP_TILE, (unsigned long)tex.allocatedSize,
         (unsigned long long)heap_bytes, (unsigned long long)heap_allocated, retired * SP_TILE, free_tiles * SP_TILE, staging_bytes, 3 * VOLUME_STAGE_TILES * SP_TILE,
         wall_ns / 1e6,
         (unsigned long)g_dev.currentAllocatedSize);
    v->initialized = YES; v->generation = generation; v->stamp = stamp; v->writes = writes; v->shadow_writes = shadow;
finish:
    t_volume_upload = NULL;
    free(slots); free(changed); free(written); free(physical);
    return ok;
}
