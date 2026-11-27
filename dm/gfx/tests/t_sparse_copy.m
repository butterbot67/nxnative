// GPU copies into a texture of a sparse pool that the host uploads whole (tex_from_storage): the copy reaches the physical memory mapped behind the texture, as the hardware's does
// (gsb_swz through the page table); a copy into a level of a texture bound from that level (sparse_view) lands in that level (tex_mtl_all); and an upload after a mapping change keeps
// what earlier copies wrote, also when the copy's command buffer is still running (the upload batch's GPU gather, or on the CPU sp_store_wait). Densha de GO!! Hashiro Yamanote Line
// streams the finer levels of its sparse ASTC textures in by buffer-to-texture copies, and every upload after a mapping change put back zeros (GitHub #2350). A gather alone leaves the physical pool it reads out of the residency set (gather_only). Run twice: with the GPU
// deswizzle (the gather on the GPU) and without it (the gather on the CPU). Texel values are literal colours
#define nvn_game_fps nvn_game_fps_mtl_default
#include "../nvn/nvn_mtl.m"
#undef nvn_game_fps
#define g_ft g_ft_hle
#include "../nvn/hle_nvn.c"
#undef g_ft
uint64_t g_t0_ns;
void *front_metal_layer(void) { return NULL; }
module_t *module_of(const void *p) { (void)p; return NULL; }
module_t *g_mod; int g_nmod;
void svc_thread_dump(void) {}
uint64_t now_ns(void) { return bp_now(); }
static int checks, failed;
#define CHECK(c, label) do { checks++; if (!(c)) { failed++; fprintf(stderr, "FAIL: %s\n", label); } else printf("PASS: %s\n", label); } while (0)
static void next_sub(void) { mtl_sub_commit(); mtl_drain(); mtl_sub_begin(); }
static int map(pool_t *virt, pool_t *phys, uint64_t voff, uint64_t poff, uint64_t size) {
    map_req req = {.phys = (NVNmemoryPool *)phys, .voff = (int64_t)voff, .poff = (int64_t)poff, .size = size};
    return h_nvnMemoryPoolMapVirtual((NVNmemoryPool *)virt, 1, (const NVNmappingRequest *)&req);
}
// A buffer-to-texture copy of the whole of level `level` (w x w) from src, through a view of that level, replayed in the open submission
static void copy_in(pool_t *cpool, NVNtexture *tx, unsigned level, unsigned w, const void *src) {
    NVNcommandBuffer cmd; h_nvnCommandBufferInitialize(&cmd, NULL);
    h_nvnCommandBufferAddCommandMemory(&cmd, (const NVNmemoryPool *)cpool, 0, 65536);
    h_nvnCommandBufferBeginRecording(&cmd);
    NVNtextureView v; h_nvnTextureViewSetDefaults(&v); h_nvnTextureViewSetLevels(&v, (int)level, 1);
    NVNcopyRegion r = {0, 0, 0, (int)w, (int)w, 1};
    h_nvnCommandBufferCopyBufferToTexture(&cmd, (NVNbufferAddress)src, tx, &v, &r, 0);
    NVNcommandHandle h = h_nvnCommandBufferEndRecording(&cmd);
    uint8_t *linear = nvn_rec_linear(h, NULL);
    state_reset(); memset(&R, 0, sizeof R); mtl_exec(linear);
    free(linear); h_nvnCommandBufferFinalize(&cmd);
}
static int words_not(const uint8_t *p, uint64_t n, uint32_t want) { int bad = 0; for (uint64_t i = 0; i < n; i += 4) bad += *(const uint32_t *)(p + i) != want; return bad; }
// Texels of level `level` (w x w) of the host texture other than want: the texture is looked up (and uploaded if its pages changed) in this submission, and read after it
static int texture_not(id<MTLTexture> mt, unsigned level, unsigned w, uint32_t want) {
    if (!mt || level >= mt.mipmapLevelCount) return -1;
    id<MTLBuffer> b = [g_dev newBufferWithLength:(NSUInteger)w * w * 4 options:MTLResourceStorageModeShared];
    if (!b) abort();
    id<MTLCommandBuffer> c = q_cb(); id<MTLBlitCommandEncoder> e = [c blitCommandEncoder];
    [e copyFromTexture:mt sourceSlice:0 sourceLevel:level sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(w, w, 1) toBuffer:b destinationOffset:0
        destinationBytesPerRow:w * 4 destinationBytesPerImage:(NSUInteger)w * w * 4];
    [e endEncoding]; [c commit]; [c waitUntilCompleted];
    return words_not(b.contents, (uint64_t)w * w * 4, want);
}
static int host_not(const tex_t *t, unsigned level, unsigned w, uint32_t want) {
    id<MTLTexture> mt = tex_mtl_all(t);
    next_sub();
    if (!mt || mt.width != t->d.width) return -1;
    return texture_not(mt, level, w, want);
}
static void run(int gpu, pool_t *virt, pool_t *phys, uint8_t *pmem, pool_t *cpool, uint8_t *cmem, uint64_t VO, uint64_t P0, uint64_t P1) {
    const uint32_t A = 0xff112233, B = 0xff445566, C = 0xff778899;
    const char *how = gpu ? "GPU gather" : "CPU gather";
    char n[200];
    g_nvn_deswz_gpu = gpu;
    NVNtextureBuilder tb; NVNtexture tx; h_nvnTextureBuilderSetDefaults(&tb);
    h_nvnTextureBuilderSetTarget(&tb, NVN_TEXTURE_TARGET_2D); h_nvnTextureBuilderSetWidth(&tb, 256); h_nvnTextureBuilderSetHeight(&tb, 256); h_nvnTextureBuilderSetLevels(&tb, 2);
    h_nvnTextureBuilderSetFormat(&tb, NVN_FORMAT_RGBA8); h_nvnTextureBuilderSetFlags(&tb, NVN_TEXTURE_FLAGS_SPARSE);
    h_nvnTextureBuilderSetStorage(&tb, (NVNmemoryPool *)virt, VO);
    CHECK(h_nvnTextureInitialize(&tx, &tb), "sparse texture of two levels");
    const tex_t *t = (const tex_t *)&tx;
    uint64_t l1 = nvn_tex_level_offset(&t->d, 1), lend = (t->L.size + 0xFFF) & ~0xFFFull;
    CHECK(l1 == 0x40000 && lend - l1 <= 0x10000, "level 0 is 256 KB of pages, level 1 at most 64 KB");
    CHECK(tex_storage_dst(t), "a texture of a sparse pool uploaded whole takes GPU writes into its storage");

    // Level 1 mapped over memory the CPU wrote (A), level 0 not: the texture is bound from level 1. A copy of B into level 1 lands there, and in the memory behind it
    for (uint64_t o = 0; o < lend - l1; o += 4) *(uint32_t *)(pmem + P1 + o) = A;
    CHECK(map(virt, phys, VO + l1, P1, lend - l1), "level 1 mapped, level 0 not");
    for (unsigned i = 0; i < 128 * 128; i++) ((uint32_t *)(cmem + 0x10000))[i] = B;
    copy_in(cpool, &tx, 1, 128, cmem + 0x10000);
    next_sub();
    NvPkg *pk = tex_get(t->serial);
    snprintf(n, sizeof n, "%s: the texture is bound from level 1 (sparse_view)", how); CHECK([pk isKindOfClass:[NvPkg class]] && pk->vbase == 1, n);
    snprintf(n, sizeof n, "%s: the copy into level 1 reaches the physical memory mapped behind it", how); CHECK(words_not(pmem + P1, 128 * 128 * 4, B) == 0, n);
    snprintf(n, sizeof n, "%s: the copy lands in level 1 of the host texture, not past its view", how); CHECK(host_not(t, 1, 128, B) == 0, n);

    // Level 0 mapped (zeros): an upload, and a copy of C into level 0. The copy's command buffer is committed and not waited for; a CPU write behind level 1 (B, what the copy
    // stored there) then uploads the texture again, which reads both copies from the physical memory. (A mapping request over pages mapped before waits for the GPU: not that)
    CHECK(map(virt, phys, VO, P0, l1), "level 0 mapped");
    for (unsigned i = 0; i < 256 * 256; i++) ((uint32_t *)(cmem + 0x20000))[i] = C;
    copy_in(cpool, &tx, 0, 256, cmem + 0x20000);
    mtl_sub_commit(); mtl_sub_begin();
    uint64_t reups = g_pkg_reuploads, done = g_done, sent = g_fence;
    *(volatile uint32_t *)(pmem + P1) = B;
    printf("%s: copy into level 0 committed as fence %llu, %llu completed when the CPU wrote\n", how, (unsigned long long)sent, (unsigned long long)done);
    snprintf(n, sizeof n, "%s: the upload after the CPU write keeps the copy into level 0", how); CHECK(host_not(t, 0, 256, C) == 0, n);
    snprintf(n, sizeof n, "%s: the CPU write uploaded the texture again", how); CHECK(g_pkg_reuploads > reups, n);
    snprintf(n, sizeof n, "%s: and the copy into level 1", how); CHECK(host_not(t, 1, 128, B) == 0, n);
    pk = tex_get(t->serial);
    snprintf(n, sizeof n, "%s: the texture is bound from level 0", how); CHECK([pk isKindOfClass:[NvPkg class]] && pk->vbase == 0, n);
    snprintf(n, sizeof n, "%s: the copy into level 0 reaches the physical memory mapped behind it", how); CHECK(words_not(pmem + P0, 256 * 256 * 4, C) == 0, n);
    uint32_t got[4] = {0}; NVNtextureView v; h_nvnTextureViewSetDefaults(&v); h_nvnTextureViewSetLevels(&v, 0, 1); NVNcopyRegion r = {0, 0, 0, 2, 2, 1};
    h_nvnTextureReadTexels(&tx, &v, &r, got);
    snprintf(n, sizeof n, "%s: ReadTexels of level 0, from the storage, reads the copy", how); CHECK(got[0] == C && got[3] == C, n);
    h_nvnTextureFinalize(&tx);
}
// A texture over a physical pool nothing on the GPU writes into, uploaded: its gather reads the pool through a buffer the upload batch holds, and leaves the pool out of the
// residency set. Through the pool's own buffer (mtl_gpu_addr) every pool behind a gathered texture was wired for good: Resident Evil 4 had 148 pools and 777 MB wired by the forest (#2350)
static void gather_only(int gpu, pool_t *virt, pool_t *gphys, uint8_t *gmem, uint64_t VO, uint64_t P) {
    const uint32_t D = 0xff99aabb;
    const char *how = gpu ? "GPU gather" : "CPU gather";
    char n[200];
    g_nvn_deswz_gpu = gpu;
    NVNtextureBuilder tb; NVNtexture tx; h_nvnTextureBuilderSetDefaults(&tb);
    h_nvnTextureBuilderSetTarget(&tb, NVN_TEXTURE_TARGET_2D); h_nvnTextureBuilderSetWidth(&tb, 128); h_nvnTextureBuilderSetHeight(&tb, 128); h_nvnTextureBuilderSetLevels(&tb, 1);
    h_nvnTextureBuilderSetFormat(&tb, NVN_FORMAT_RGBA8); h_nvnTextureBuilderSetFlags(&tb, NVN_TEXTURE_FLAGS_SPARSE);
    h_nvnTextureBuilderSetStorage(&tb, (NVNmemoryPool *)virt, VO);
    CHECK(h_nvnTextureInitialize(&tx, &tb), "sparse texture of one level");
    const tex_t *t = (const tex_t *)&tx;
    for (uint64_t o = 0; o < 0x10000; o += 4) *(uint32_t *)(gmem + P + o) = D;
    snprintf(n, sizeof n, "%s: the texture mapped over a pool only read", how); CHECK(map(virt, gphys, VO, P, 0x10000), n);
    int res = g_pool_res_n;
    snprintf(n, sizeof n, "%s: the upload reads the pool", how); CHECK(host_not(t, 0, 128, D) == 0, n);
    snprintf(n, sizeof n, "%s: and leaves it out of the residency set (pools resident %d, before %d)", how, g_pool_res_n, res); CHECK(g_pool_res_n == res, n);
    h_nvnTextureFinalize(&tx);
}
// A buffer copy through a sparse virtual address must invalidate uploads from its physical pages, including textures reached through the page table.
static void buffer_alias(pool_t *virt, pool_t *phys, uint8_t *pmem, uint8_t *cmem) {
    const uint64_t vo = 0x500000, po = 0x100000, n = 0x10000;
    const uint32_t old = 0xff123456, copied = 0xffabcdef;
    dm_guest_write_prepare(pmem + po, n);
    for (uint64_t i = 0; i < n; i += 4) { *(uint32_t *)(pmem + po + i) = old; *(uint32_t *)(cmem + 0x40000 + i) = copied; }
    CHECK(map(virt, phys, vo, po, n), "buffer-copy destination mapped to physical pages");
    tex_t physical = {.magic = MAGIC('T', 'E', 'X', 0), .serial = nvn_new_serial(), .pool = phys, .mem = pmem + po, .off = po, .has_layout = 1};
    physical.d = (nvn_texdesc){.target = NVN_TEXTURE_TARGET_2D, .format = NVN_FORMAT_RGBA8, .width = 128, .height = 128, .depth = 1, .levels = 1, .samples = 1};
    nvn_tex_layout(&physical.d, &physical.L);
    NVNtextureBuilder tb; NVNtexture tx; h_nvnTextureBuilderSetDefaults(&tb);
    h_nvnTextureBuilderSetTarget(&tb, NVN_TEXTURE_TARGET_2D); h_nvnTextureBuilderSetWidth(&tb, 128); h_nvnTextureBuilderSetHeight(&tb, 128);
    h_nvnTextureBuilderSetFormat(&tb, NVN_FORMAT_RGBA8); h_nvnTextureBuilderSetFlags(&tb, NVN_TEXTURE_FLAGS_SPARSE);
    h_nvnTextureBuilderSetStorage(&tb, (NVNmemoryPool *)virt, vo);
    CHECK(h_nvnTextureInitialize(&tx, &tb), "texture over the sparse destination initialized");
    mtl_tex_cpu_written(&physical);
    CHECK(host_not(&physical, 0, 128, old) == 0 && host_not((const tex_t *)&tx, 0, 128, old) == 0, "physical and sparse textures uploaded before the copy");
    mtl_sub_copy((uint64_t)(uintptr_t)(cmem + 0x40000), (uint64_t)(uintptr_t)(virt->mem + vo), n);
    next_sub();
    CHECK(words_not(pmem + po, n, copied) == 0, "buffer copy writes the physical pages");
    CHECK(host_not(&physical, 0, 128, copied) == 0, "completed sparse buffer copy invalidates the physical texture");
    CHECK(host_not((const tex_t *)&tx, 0, 128, copied) == 0, "completed sparse buffer copy invalidates the sparse texture");
    CHECK(tex_mtl_all(&physical) && tex_mtl_all((const tex_t *)&tx), "both destination textures accessed in the copy's submission");
    for (uint64_t i = 0; i < n; i += 4) *(uint32_t *)(cmem + 0x40000 + i) = old;
    struct { op_hdr c; uint64_t a[3]; op_hdr bc; p_blend_color col; op_hdr end; } ops = {
        .c = {OP_COPY_B2B, sizeof(op_hdr) + 24}, .a = {(uintptr_t)(cmem + 0x40000), (uintptr_t)(virt->mem + vo), n},
        .bc = {OP_BLEND_COLOR, sizeof(op_hdr) + sizeof(p_blend_color)}, .end = {OP_END, sizeof(op_hdr)}};
    mtl_exec((const uint8_t *)&ops);
    id<MTLTexture> direct = tex_mtl_all(&physical), mapped = tex_mtl_all((const tex_t *)&tx);
    next_sub();
    CHECK(texture_not(direct, 0, 128, old) == 0, "same-submission sparse copy invalidates the physical texture");
    CHECK(texture_not(mapped, 0, 128, old) == 0, "same-submission sparse copy invalidates the sparse texture");
    CHECK(host_not(&physical, 0, 128, old) == 0, "physical upload includes the preceding copy's completion stamp");
    for (uint64_t i = 0; i < n; i += 4) *(uint32_t *)(cmem + 0x40000 + i) = copied;
    mtl_sub_copy((uintptr_t)(cmem + 0x40000), (uintptr_t)(virt->mem + vo), n);
    CHECK(map(virt, NULL, vo, 0, n), "destination unmapped before the copy completes");
    next_sub();
    CHECK(words_not(pmem + po, n, copied) == 0, "copy still writes the physical pages retained by its Metal buffer");
    CHECK(host_not(&physical, 0, 128, copied) == 0, "completion invalidates the physical destination after unmapping");
    mtl_tex_release(&physical); h_nvnTextureFinalize(&tx);
}
static uint64_t volume_block(id<MTLTexture> texture, unsigned z) {
    id<MTLBuffer> buffer = [g_dev newBufferWithLength:256 options:MTLResourceStorageModeShared];
    id<MTLCommandBuffer> cb = q_cb();
    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
    [blit copyFromTexture:texture sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, z)
        sourceSize:MTLSizeMake(4, 4, 1) toBuffer:buffer destinationOffset:0 destinationBytesPerRow:256 destinationBytesPerImage:256];
    [blit endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    CHECK(cb.status == MTLCommandBufferStatusCompleted, "volume readback completed");
    return *(uint64_t *)buffer.contents;
}

static void volume_sample_holes(id<MTLTexture> texture, MTLSize tile, id<MTLTexture> dense) {
    NSString *source = @"#include <metal_stdlib>\nusing namespace metal;\n"
        "kernel void holes(texture3d<float> t [[texture(0)]], device float4 *out [[buffer(0)]],"
        "constant uint2 &tile [[buffer(1)]], texture3d<float> dense [[texture(1)]]) {"
        "  constexpr sampler point(coord::normalized, address::repeat, filter::nearest);"
        "  constexpr sampler linear(coord::normalized, address::clamp_to_edge, filter::linear);"
        "  float3 size(t.get_width(), t.get_height(), t.get_depth());"
        "  out[0] = t.sample(point, float3(0.5, 0.5, 32.5) / size, level(0));"
        "  out[1] = t.sample(linear, float3(tile.x, 0.5, 32.5) / size, level(0));"
        "  out[2] = t.sample(linear, float3(0.5, tile.y, 32.5) / size, level(0));"
        "  out[3] = t.sample(linear, float3(0.5, 0.5, 32) / size, level(0));"
        "  out[4] = t.sample(linear, (size + float3(2)) / size, level(0));"
        "  float3 coords[] = {float3(0.5), float3(tile.x, 0.5, 0.5), float3(0.5, tile.y, 0.5),"
        "                    float3(0.5, 0.5, 1), size - 0.5, size + 0.25, float3(0.5, 0.5, 32.5)};"
        "  for (uint i = 0; i < 7; ++i) {"
        "     float3 p = coords[i] / size;"
        "     bool nearest = i == 0 || i == 4 || i == 6;"
        "     out[5+i] = nearest ? t.sample(point, p, level(0)) : t.sample(linear, p, level(0));"
        "     out[12+i] = nearest ? dense.sample(point, p, level(0)) : dense.sample(linear, p, level(0));"
        "  }"
        "}";
    NSError *error;
    id<MTLLibrary> library = [g_dev newLibraryWithSource:source options:nil error:&error];
    id<MTLFunction> function = [library newFunctionWithName:@"holes"];
    id<MTLComputePipelineState> pipeline = function ? [g_dev newComputePipelineStateWithFunction:function error:&error] : nil;
    CHECK(pipeline != nil, "sparse sampling test pipeline");
    if (!pipeline) return;
    id<MTLTexture> view = [texture newTextureViewWithPixelFormat:texture.pixelFormat textureType:MTLTextureType3D
                                                        levels:NSMakeRange(0, 1) slices:NSMakeRange(0, 1)];
    CHECK(view != nil, "native volume supports a sampled texture view");
    id<MTLBuffer> result = [g_dev newBufferWithLength:19 * 4 * sizeof(float) options:MTLResourceStorageModeShared];
    id<MTLCommandBuffer> cb = q_cb();
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    uint32_t dims[] = {(uint32_t)tile.width, (uint32_t)tile.height};
    [e setComputePipelineState:pipeline];
    [e setTexture:view ?: texture atIndex:0];
    [e setTexture:dense ?: texture atIndex:1];
    [e setBuffer:result offset:0 atIndex:0];
    [e setBytes:dims length:sizeof dims atIndex:1];
    [e dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
    [e endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    CHECK(cb.status == MTLCommandBufferStatusCompleted, "sampling native volume completed");
    const float *values = result.contents;
    if (!dense) {
        for (unsigned i = 0; i < 5; i++)
            CHECK(values[i*4] == 0 && values[i*4+1] == 0 && values[i*4+2] == 0 && values[i*4+3] == 1,
                  "empty volume sample matches the decoded dense zero block");
    } else {
        for (unsigned i = 0; i < 7; i++)
            CHECK(!memcmp(values + (5+i)*4, values + (12+i)*4, 4 * sizeof(float)),
                  "point, boundary or edge sample matches the dense reference");
    }
}

static void volume_edge_reference(const tex_t *t, NvSparseVolume *v, id<MTLTexture> backing,
                                  pool_t *virt, pool_t *phys, uint8_t *pmem, uint64_t vo) {
    const uint64_t page = 0x4000, po = 0x1b0000;
    size_t bpb = t->d.format == NVN_FORMAT_RGBA_DXT1 ? 8 : 16;
    MTLOrigin edge = MTLOriginMake(t->d.width - 4, t->d.height - 4, t->d.depth - 1);
    size_t offset = nvn_bl_offset((uint32_t)(edge.x / 4 * bpb), (uint32_t)(edge.y / 4),
                                  (uint32_t)edge.z, v->columns * 64, v->rows, v->th, v->td, nvn_gob_order(&t->d));
    memset(pmem + po, 0, page);
    uint8_t expected[16] = {0, 0xf8};
    memcpy(pmem + po + offset % page, expected, bpb);
    CHECK(map(virt, phys, vo + (offset & ~(page - 1)), po, page), "right/bottom/back guest edge mapped");
    next_sub();
    CHECK(tex_mtl(t) == backing, "edge mapping preserves sparse texture identity");
    uint64_t stamp;
    id<MTLTexture> dense = pkg_upload(t, &stamp, nil, 0, nil, NULL, 0, NULL);
    next_sub();
    CHECK(dense && !dense.isSparse && dense.width == backing.width && dense.depth == backing.depth,
          "full-size dense reference reconstructed from guest storage");
    if (dense) {
        id<MTLBuffer> out = [g_dev newBufferWithLength:512 options:MTLResourceStorageModeShared];
        id<MTLCommandBuffer> cb = q_cb();
        id<MTLBlitCommandEncoder> e = [cb blitCommandEncoder];
        [e copyFromTexture:backing sourceSlice:0 sourceLevel:0 sourceOrigin:edge sourceSize:MTLSizeMake(4,4,1)
                   toBuffer:out destinationOffset:0 destinationBytesPerRow:256 destinationBytesPerImage:256];
        [e copyFromTexture:dense sourceSlice:0 sourceLevel:0 sourceOrigin:edge sourceSize:MTLSizeMake(4,4,1)
                   toBuffer:out destinationOffset:256 destinationBytesPerRow:256 destinationBytesPerImage:256];
        [e endEncoding];
        [cb commit]; [cb waitUntilCompleted];
        CHECK(cb.status == MTLCommandBufferStatusCompleted, "edge readback completed");
        CHECK(!memcmp(out.contents, expected, bpb) && !memcmp(out.contents, (uint8_t *)out.contents + 256, bpb),
              "all compressed bytes of the final edge block match guest and dense data");
        volume_sample_holes(backing, v->tile, dense);
        defer_obj_release(dense);
    }
    CHECK(map(virt, NULL, vo + (offset & ~(page - 1)), 0, page), "clear edge fixture mapping");
    next_sub();
}

static void native_volume(pool_t *virt, pool_t *phys, uint8_t *pmem, NVNformat format, uint64_t vo, MTLSize dims, BOOL compare) {
    const uint64_t po = 0x1a0000, page = 0x4000, first = 0xf123456789abcdef;
    *(uint64_t *)(pmem + po) = first;
    NVNtextureBuilder builder;
    NVNtexture texture;
    h_nvnTextureBuilderSetDefaults(&builder);
    h_nvnTextureBuilderSetTarget(&builder, NVN_TEXTURE_TARGET_3D);
    h_nvnTextureBuilderSetSize3D(&builder, (int)dims.width, (int)dims.height, (int)dims.depth);
    h_nvnTextureBuilderSetFormat(&builder, format);
    h_nvnTextureBuilderSetFlags(&builder, NVN_TEXTURE_FLAGS_SPARSE);
    h_nvnTextureBuilderSetStorage(&builder, (NVNmemoryPool *)virt, vo);
    CHECK(h_nvnTextureInitialize(&texture, &builder), "exact sparse compressed descriptor initialized");
    const tex_t *t = (const tex_t *)&texture;
    if (compare) {
        tex_t unsupported = *t;
        id<MTLTexture> made = nil;
        unsupported.d.levels = 2;
        CHECK(!volume_sparse_make(&unsupported, &made) && !made, "multiple mips stay on dense path");
        unsupported = *t;
        unsupported.d.flags |= NVN_TEXTURE_FLAGS_IMAGE;
        CHECK(!volume_sparse_make(&unsupported, &made) && !made, "image-write descriptor stays on dense path");
    }
    CHECK(map(virt, phys, vo, po, page), "native initial mapping");
    mtl_reg_tex(814, t, NULL);
    id<MTLTexture> backing = tex_mtl(t);
    NvSparseVolume *v = objc_getAssociatedObject(backing, &volume_sparse_key);
    CHECK(v != nil, "exact descriptor uses native placement backing");
    if (v) {
        next_sub();
        CHECK(volume_block(backing, 0) == first, "native mapped block matches guest bytes");
        volume_sample_holes(backing, v->tile, nil);
        if (compare) volume_edge_reference(t, v, backing, virt, phys, pmem, vo);
        NSUInteger z = 128;
        uint64_t offset = volume_gob(v, 0, 0, z);
        uint64_t base = offset & ~(page - 1);
        CHECK(offset % page == 0, "late test mapping starts on an aligned guest page");
        if (format == NVN_FORMAT_RGBA_DXT1)
            CHECK(volume_block(backing, (unsigned)z) == 0, "immutable default is a compressed zero block");
        id<MTLBuffer> prior = [g_dev newBufferWithLength:256 options:MTLResourceStorageModeShared];
        res_add(prior);
        id<MTL4ComputeCommandEncoder> read = [g_cb computeCommandEncoder];
        [read barrierAfterQueueStages:MTLStageAll beforeStages:MTLStageAll visibilityOptions:resource_vis()];
        enc_b_copy_texture_buffer(read, backing, 0, 0, MTLOriginMake(0, 0, 0),
            MTLSizeMake(4, 4, 1), prior, 0, 256, 256);
        m4_end(read);
        mtl_sub_commit();
        CHECK(map(virt, NULL, vo, 0, page), "native unmap original region");
        CHECK(map(virt, phys, vo + base, po, page), "native maps same guest page at a new Z tile");
        mtl_sub_begin();
        CHECK(tex_mtl(t) == backing, "native remap preserves Metal texture identity");
        next_sub();
        CHECK(*(uint64_t *)prior.contents == first, "previous native GPU reader finishes before remap");
        CHECK(volume_block(backing, (unsigned)z) == first, "late tile is uploaded");
        const uint64_t edited = 0x1234fccd99887766;
        *(uint64_t *)(pmem + po) = edited;
        next_sub();
        CHECK(tex_mtl(t) == backing, "CPU write preserves native texture identity");
        next_sub();
        CHECK(volume_block(backing, (unsigned)z) == edited, "dirty physical page refreshes an already occupied tile");

        if (format == NVN_FORMAT_RGBA_DXT1)
            CHECK(volume_block(backing, 0) == 0, "old tile reverts to immutable default");
        CHECK(g_volume_stage[0].length <= (8 << 20) && g_volume_stage[1].length <= (8 << 20)
              && g_volume_stage[2].length <= (8 << 20), "native upload staging slots are bounded");
        defer_obj_release(prior);
        CHECK(map(virt, NULL, vo + base, 0, page), "clear late test mapping");
    }
    mtl_reg_tex(814, NULL, NULL);
    h_nvnTextureFinalize(&texture);
}

static void native_heap_retirement(void) {
    const size_t requested = 2 * SP_HEAP_TILES + 1;
    uint32_t *slots = calloc(requested, sizeof *slots);
    if (!slots) abort();
    pthread_mutex_lock(&g_sp_mu);
    size_t allocated = 0;
    while (allocated < requested && sp_slot(&slots[allocated])) allocated++;
    for (size_t i = 0; i < allocated; i++) sp_release(slots[i]);
    pthread_mutex_unlock(&g_sp_mu);
    free(slots);
    CHECK(allocated == requested, "test reserves slots across several sparse heap slabs");
    volume_trim_heaps();
    CHECK([g_sp_heaps indexOfObjectIdenticalTo:NSNull.null] == NSNotFound,
          "slab with retiring slots stays committed before its fence");
    next_sub();
    mtl_drain();
    volume_trim_heaps();
    CHECK([g_sp_heaps indexOfObjectIdenticalTo:NSNull.null] != NSNotFound,
          "completed excess empty placement slab is returned");
    CHECK(g_sp_heaps[g_volume_default_slot / SP_HEAP_TILES] != NSNull.null,
          "default tile prevents release of its placement slab");
}

void crash_install(void);
int main(void) { @autoreleasepool {
    alarm(120); if (setvbuf(stdout, NULL, _IONBF, 0)) abort();
    crash_install();   // the CPU's write into protected physical memory goes through the page-fault hook, as in production
    mtl_init(); mtl_sub_begin();
    int gpu = g_nvn_deswz_gpu;
    CHECK(gpu, "the GPU deswizzle is available");
    uint8_t *pmem = NULL, *cmem = NULL; posix_memalign((void **)&pmem, 16384, 2 << 20); memset(pmem, 0, 2 << 20);
    posix_memalign((void **)&cmem, 16384, 1 << 20); memset(cmem, 0, 1 << 20);
    pool_t phys = {0}, virt = {0}, cpool = {0}; pool_builder_t pb = {.mem = pmem, .size = 2 << 20, .flags = 0x24};
    CHECK(h_nvnMemoryPoolInitialize((NVNmemoryPool *)&phys, (NVNmemoryPoolBuilder *)&pb), "physical pool");
    uint8_t *gmem = NULL; posix_memalign((void **)&gmem, 16384, 1 << 20); memset(gmem, 0, 1 << 20);
    pool_t gphys = {0}; pb = (pool_builder_t){.mem = gmem, .size = 1 << 20, .flags = 0x24};
    CHECK(h_nvnMemoryPoolInitialize((NVNmemoryPool *)&gphys, (NVNmemoryPoolBuilder *)&pb), "physical pool only read");
    pb = (pool_builder_t){.mem = cmem, .size = 1 << 20, .flags = 0x24};
    CHECK(h_nvnMemoryPoolInitialize((NVNmemoryPool *)&cpool, (NVNmemoryPoolBuilder *)&pb), "command and source pool");
    pb = (pool_builder_t){.size = DM_GAME_APP_POOL + (1ull << 32), .flags = NVN_MEMORY_POOL_FLAGS_VIRTUAL};   // larger than the application pool: sparse from the start
    CHECK(h_nvnMemoryPoolInitialize((NVNmemoryPool *)&virt, (NVNmemoryPoolBuilder *)&pb), "sparse virtual pool");
    // A mapping nowhere near the textures makes the pool sparse; level 1's 4 KB-aligned offsets inside 16 KB pages keep the textures read through the page table
    CHECK(map(&virt, &phys, 0x10000000, 0x1F0000, 0x1000), "a first mapping");
    CHECK(nvn_sparse_pool(&virt), "the pool reads through its page table");
    run(1, &virt, &phys, pmem, &cpool, cmem, 0x100000, 0x000000, 0x040000);
    gather_only(1, &virt, &gphys, gmem, 0x300000, 0x00000);
    run(0, &virt, &phys, pmem, &cpool, cmem, 0x200000, 0x080000, 0x0C0000);
    gather_only(0, &virt, &gphys, gmem, 0x400000, 0x10000);
    g_nvn_deswz_gpu = gpu;
    buffer_alias(&virt, &phys, pmem, cmem);
    if (volume_sparse_enabled()) {
        native_volume(&virt, &phys, pmem, NVN_FORMAT_RGBA_DXT1, 0x100000000, MTLSizeMake(1664,448,1344), NO);
        native_volume(&virt, &phys, pmem, NVN_FORMAT_BPTC_UFLOAT, 0x140000000, MTLSizeMake(1664,448,1344), NO);
        if (getenv("DM_TEST_GENERAL_SPARSE_3D")) {
            setenv("DM_NVN_SPARSE_3D_GENERAL", "1", 1);
            MTLSize families[] = {MTLSizeMake(768,768,736), MTLSizeMake(1408,256,1008)};
            for (unsigned i = 0; i < 2; i++) {
                native_volume(&virt, &phys, pmem, NVN_FORMAT_RGBA_DXT1, 0x190000000, families[i], YES);
                native_volume(&virt, &phys, pmem, NVN_FORMAT_BPTC_UFLOAT, 0x190000000, families[i], YES);
            }
        }
        native_heap_retirement();
    }
    h_nvnMemoryPoolFinalize((NVNmemoryPool *)&virt); h_nvnMemoryPoolFinalize((NVNmemoryPool *)&cpool); h_nvnMemoryPoolFinalize((NVNmemoryPool *)&phys);
    h_nvnMemoryPoolFinalize((NVNmemoryPool *)&gphys);
    mtl_sub_commit(); mtl_drain(); free(pmem); free(cmem); free(gmem);
    printf("sparse copies: %d checks, %d failed\n", checks, failed); return failed != 0;
} }
