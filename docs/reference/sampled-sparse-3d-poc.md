# Historical Metal placement prototype for sampled compressed 3D textures

This working historical proof of concept is for technical review of [issue #3409](https://github.com/seedds/nxnative/issues/3409). It is based on `f856c78d578fcd9f55a5cfb2368d10fa65eb6102` and is not merge-ready. The two sparse volume includes are byte-identical to the validated local production B source. This branch extracts their sparse-specific integration and synthetic fixtures. Production B also includes the independent empty indexed draw and Maxwell interpolation corrections. Neither is a dependency or part of this branch. The historical dense upload experiments and memory census are omitted. Dense fallback uses the base implementation. The census hooks in the byte-identical core are inert here. The original repository [MIT license](../../LICENSE) and copyright notice apply.

## Allocation and sampling

Guest virtual pages can be unmapped or alias the same backing. In one six-volume sample, 230.75 MiB of mapped virtual coverage referenced 1.125 MiB of unique guest backing, while dense Metal destinations allocated 4,032 MiB. Metal placement keeps the logical texture and maps 64 KiB heap slots to occupied tiles. Guest page coverage and Metal tile coverage use different geometry. The first observed native six-volume cohort reduced compressed upload output from 3,344.25 MiB to 13.5 MiB.

Raw sparse BC1 holes sample alpha zero on the tested M1. Dense compressed zero blocks sample alpha one. A shared immutable zero-compressed tile supplies the dense-equivalent default. Occupied tiles use separate slots. Tested unsigned BC6H holes matched the dense zero-block control directly. The prototype does not deduplicate populated tiles.

The backend defaults off. Enable `DM_NVN_SPARSE_3D=1` to test the original dimension gate and add `DM_NVN_SPARSE_3D_GENERAL=1` for descriptor-driven selection. It checks sampled usage, a single mip and sample, compatible BC1 or unsigned BC6H formats, block-linear guest layout and coverage, complete edge blocks, Metal device and queried tile support, and level-zero placement outside the mip tail. Unsupported descriptors use the base fallback path.

The backend snapshots guest page identity, observes mapping generations and dirty writes, and updates occupied or changed tiles. It clips compressed copies at texture edges. Three 8 MiB staging slots are tied to upload completion. Mapping and upload commands are ordered on the Metal queue. Freed slots retire behind GPU fences, and completed empty slabs can be returned.

## Review limits

- Later GPU writes to a previously admitted sparse volume can abort. Initial destination guards cover known paths. General writable migration and preservation of already-encoded readers need implementation.
- Some metadata or staging allocation failures can abort. A refresh can record mappings before all staging is ready. Transactional preparation, preservation of the old authoritative generation and handling of partial queue execution need a defined failure contract.
- Aliases and views need coordinated ownership and generation changes when a representation is replaced. Remap and teardown races and allocation failure recovery need targeted coverage.
- Newer upstream includes host-page shadow synchronization and writeback, alias visibility and newer ownership and submission rules. A port needs to integrate with those paths, including the changes starting at `48781edc`. This branch preserves the historical implementation for review while current-main integration awaits maintainer guidance.
- Gameplay evidence is from one title on an M1 MacBook Air. Other devices and titles, and correctness for general write usage, remain unvalidated.

## Production B gameplay evidence

The extended M1 capture recorded 587,497 intervals across 2h 43m 32s of summed host intervals, including menus and idle periods. It averaged 59.874 FPS with 16.956 ms P99 and a 6,662 MiB peak sampled process footprint. It logged 56 native admissions across five dimension families, three additional families compared with prior documented gameplay, dedicated staging capped at 24 MiB and four completed 256 MiB slabs returned. The capture logged no GPU execution errors, OOMs, dropped texture uploads or sparse write aborts.

Two fully occupied 640 × 512 × 512 cohorts caused approximately 521 and 526 ms stalls. Transient Metal `currentAllocatedSize` readings approached 15,000 MiB and fell afterward. There was no simultaneous resource inventory, and the device allocation counter does not measure total physical residency. These observations describe the complete B build and its actual route. B's independent draw and interpolation corrections also contribute to the observed performance and visual behavior.

## Synthetic fixture

On Apple Silicon with the Metal 4 SDK, from the repository root:

```sh
make -C dm/gfx/tests GAME=010015100B514000 t_sparse_copy
cd dm/gfx/tests
DM_NVN_SPARSE_3D=1 DM_TEST_GENERAL_SPARSE_3D=1 DM_NVN_ENC_THREAD=0 MTL_DEBUG_LAYER=1 ./t_sparse_copy
DM_NVN_SPARSE_3D=1 DM_TEST_GENERAL_SPARSE_3D=1 DM_NVN_ENC_THREAD=1 MTL_DEBUG_LAYER=1 ./t_sparse_copy
```

The existing Makefile rule generates a profile header and compiles the repository's host Metal kernels. The profile supplies compile-time configuration. All fixture payloads are synthetic. The tests exercise tile mapping, point and filtered default sampling, dense-reference edge comparisons, dirty refresh, prior-reader ordering, and completed slab retirement. The focused extraction passed 294 checks per mode with Metal API Validation on an M1 and Xcode 27.2. The extraction has no independent game run. Historical production B gameplay evidence above is separate.

AI assisted engineering, analysis and drafting. The human contributor directed the investigation, performed gameplay validation and assessed rendering and performance.
