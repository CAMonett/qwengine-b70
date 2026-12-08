# Port 17: Video Input and Content-Hashed Multimodal Prefix Caching

Ported from `joeldeteves/qwengine@7cbcfc6` (video input parts only; B70's image ViT encoder and `[11, 11, 10]` 3D M-RoPE kernels were already in place).

## Scope and Architecture

### Implemented
- **Video decoding & frame sampling (`src/io/video_preprocess.{h,cpp}`, `src/io/image_preprocess.{h,cpp}`):**
  - Qwen3-VL / Qwen4 linspace frame sampling (`sample_video_frame_indices`, default `2.0 fps`, `min_frames = 4`, `max_frames = 64`, even frame count matching `temporal_patch_size = 2`) and per-temporal-pair midpoint timestamps (`compute_video_pair_timestamps`).
  - Encoded video containers (`.mp4`, `.webm`, `.mkv`, `.mov`) decoded via optional runtime `ffprobe` + `ffmpeg` subprocesses (`fork` + `execvp`, no shell invocation, bounded stdout, timeout, RAII temp file cleanup, clean `InvalidRequest` error if `ffprobe`/`ffmpeg` are absent on `PATH`).
  - Direct video frame arrays (`"type": "video"` with array of image `data:` URIs / `file://` / local paths) decoded in-process via vendored `stb_image` with zero `ffmpeg` dependency.
  - Multi-frame spatial-merge-block BF16 patch packing (`pack_rgb8_frames`, padding odd frame counts by repeating the final frame) and deterministic 64-bit content hashing (`compute_media_content_hash`) over modality, `grid_thw`, `frame_timestamps`, and `patches_bf16`.
  - **No remote URL fetching:** `http://` and `https://` URLs are rejected cleanly with HTTP 400 (`invalid_request`) unless explicitly fetched by a caller; no network fetch is performed.
- **Qwen4 timestamp tokens, temporal 3D M-RoPE & prefix salts (`src/text/chat_template.cpp`, `src/text/frontend.{h,cpp}`, `src/model/runtime.{h,cpp}`):**
  - Chat template emits `{"type": "video"}` for `ChatContentPart::Kind::Video` (rejected on `system`/`developer` messages).
  - `Frontend::prepare` expands `[<|vision_start|>, <|video_pad|>, <|vision_end|>]` into `grid_t` temporal blocks, each prefixed with tokenized `<%.1f seconds>` timestamps and wrapped in `<|vision_start|> ... <|vision_end|>`, recording per-pair `frame_token_offsets`, `mrope_pos_delta`, and 64-token `page_salts`.
  - `ModelRuntime::prefill` encodes multi-frame videos through the existing SYCL `vision_encode` (which already builds per-temporal-pair `cu_seqlens`) and assigns strictly increasing temporal coordinates on the existing `[11, 11, 10]` 3D M-RoPE kernels — **zero SYCL kernel edits required**.
- **Content-hashed KV page prefix caching (`src/engine/page_pool.{h,cpp}`, `src/engine/engine.cpp`):**
  - Extended `hash_page_tokens`, `PageMeta`, `match_prefix`, and `register_complete_page` with an optional 64-bit `salt` (`0` for pure-text standard-1D pages, preserving text-only prefix sharing).
  - `Engine::Impl` registers multimodal pages with `page_salts` (and `compute_decode_page_salt` beyond the prompt), saves checkpoints on safe 64-token boundaries outside media spans, skips `vision_encode` completely on prefix-cache hits, and prevents collisions between distinct videos/images of identical dimensions.
- **OpenAI API & CLI flags (`src/serve/request.h`, `src/serve/openai_chat_request.cpp`, `src/serve/translate.cpp`, `src/serve/cli_common.cpp`, `apps/cli/*`):**
  - `/v1/chat/completions` accepts `video_url` (string or `{"url", "fps"}`), `video` (URL string or array of frame URLs with optional `fps` in `(0, 120]`), `image_url`, and `image`, while continuing to reject audio modalities and media on `system`/`developer` roles.
  - Added engine flags `--vision-min-pixels`, `--vision-max-pixels`, `--vision-video-min-pixels`, `--vision-video-max-pixels`, `--vision-video-fps`, `--vision-max-frames`, `--vision-max-media-bytes` and repeatable CLI flag `--video PATH|URL`.

### Excluded (Out of Scope)
- No remote `libcurl` HTTP(S) fetching or `--allow-remote-media` flag.
- Existing B70 SYCL image ViT and QSA 3D M-RoPE kernels were reused as-is rather than replaced.

## Gate Results

| Gate | Result | Evidence |
|---|---|---|
| AOT `bmg_g31` full build | **PASS (0 register spills)** | `ninja -C ./build-bmg` (`ZERO_SPILLS`) |
| `ctest` suite | **8/8 PASS (48.80 s)** | [port17_ctest.log](logs/port17_ctest.log) |
| 48-token greedy parity (TP1 `--spec none`) | **EXACT** vs `opt10_greedy48_tp1.err` | [port17_greedy48_tp1.err](logs/port17_greedy48_tp1.err) |
| 48-token greedy parity (TP2 `--spec none`) | **EXACT** vs `opt10_greedy48_tp2.err` | [port17_greedy48_tp2.err](logs/port17_greedy48_tp2.err) |
| 48-token greedy parity (TP2+DF2 `--spec dflash`) | **EXACT** vs `opt10_greedy48_tp2_df2.err` | [port17_greedy48_tp2_df2.err](logs/port17_greedy48_tp2_df2.err) |
| Existing image tests (`test_vision` 1–5 + E2E image) | **PASS** | [port17_ctest.log](logs/port17_ctest.log), [port17_video_e2e.log](logs/port17_video_e2e.log) |
| Video unit & oracle tests (`test_vision` 6–8 + `test_paged_parallel`) | **PASS** | [port17_ctest.log](logs/port17_ctest.log) |
| Real Qwen4-35B-A3B TP2 E2E video + prefix cache | **PASS** | [port17_video_e2e.log](logs/port17_video_e2e.log) |

## Video Oracle Verification and Tolerances

### Unit & Numerical Oracle Checks (`test_vision`, `test_paged_parallel`)
1. **Frame sampling & midpoint timestamps:** Verified exact equality (`tol = 0` for indices, `|err| < 1e-9 s` for timestamps) against the Qwen3-VL / Qwen4 linspace formula (`30 frames @ 10 fps -> [0, 5, 11, 17, 23, 29]`, midpoints `[0.25, 1.40, 2.60] s`; `20 frames @ 10 fps -> [0, 6, 12, 19]`, midpoints `[0.30, 1.55] s`).
2. **Multi-frame BF16 patchify (`grid_t = 3`, 5-frame odd-padded & 6-frame):** **Bit-exact BF16** (`0` ULP error) on every channel and temporal slot (`dt = 0, 1`, including repeated final frame), plus 1-bit pixel flip detection in `content_hash`.
3. **Programmatic `.mp4` container & in-process frame-array decoding:** Synthesized 2s 10fps `64x64` red→blue `.mp4` via `ffmpeg` in `/tmp` (deleted on exit; no media committed) and 4-frame PPM `data:` URI array; verified `grid = (2, 4, 4)`, strictly increasing pair timestamps, normalized red/blue channel signs (`> +0.5` / `< -0.5`), and clean rejection of `https://` URLs.
4. **Temporal axis of `[11, 11, 10]` 3D M-RoPE (`grid_t = 3`):** Verified `qsa_qk_norm_rope` with strictly increasing temporal coordinates `t in {10, 20, 30}` against CPU FP32 oracle within `rel_l2 < 1e-2` (BF16 output quantization floor).
5. **Content-hashed `PagePool` prefix caching:** Verified same-salt video hit (`pos = 128`), zero collision on differing video salt with identical token IDs (`pos = 64`, pure-text prefix only), and zero collision with unsalted text-only lookups.

### End-to-End Qwen4-35B-A3B TP2 Verification ([port17_video_e2e.log](logs/port17_video_e2e.log))
Synthesized two 2s 10fps `256x256` H.264 `.mp4` clips in `/tmp` (Clip A: solid red → solid blue; Clip B: solid green → solid yellow) and a 4-frame PPM `data:` URI array (red → green):
- **CLI `--video` (TP2, `chunk=4096`, greedy, 197 prompt tokens):**
  - `vision_encode`: 512 patches → 128 visual tokens in `74.3 ms` (cold), `26–33 ms` (warm).
  - Output: `"The video begins with a solid red screen and then transitions to a solid blue screen."`
- **Server `--tp 2 --parallel 4` (`/v1/chat/completions`, greedy):**
  - **Req 1 (Clip A `.mp4`, cold):** `"red, blue"` — exact match with single-slot CLI at `--prefill-chunk 192`.
  - **Req 2 (Clip A `.mp4`, cached):** `"red, blue"` — **`slot 0 reused 192 tokens from prefix cache`**, **ViT skipped completely** (4 total `vision_encode` invocations across 5 visual requests; prefill dropped from `376 ms` to `17 ms`).
  - **Req 3 (Clip B `.mp4`, identical 256×256 2s shape & 197 prompt tokens):** `"green, yellow"` — zero cache collision.
  - **Req 4 (`"type": "video"` 4-frame PPM `data:` URI array, zero `ffmpeg`):** `"1. red\n2. green"` (`vision_encode` `26.1 ms`).
  - **Req 5 (remote `https://example.com/clip.mp4`):** HTTP 400 (`invalid_request`, not fetched).
  - **Req 6 (`image_url` solid red PPM):** `"red"`.
