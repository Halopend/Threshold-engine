import Metal

/// Draws a quarter of the pixels, every other one across and down, and fills in those between them where the ones around
/// agree: the same surface, as far, facing the same way and coloured by the same. The rest are drawn as always, so an edge
/// or anything thin that a drawn pixel met is as sharp as before. Only something thinner than two pixels can be missed.
struct FillIn {
    /// Which pixels a pass draws.
    enum Pixels: UInt32 { case all, everyOther, listed }
    private let fill: MTLComputePipelineState, tally: MTLComputePipelineState

    init(library: MTLLibrary, device: MTLDevice) throws {
        fill = try device.makeComputePipelineState(function: library.makeFunction(name: "fillIn")!)
        tally = try device.makeComputePipelineState(function: library.makeFunction(name: "tally")!)
    }

    /// Room for a list: how many, then the groups they make, then the pixels.
    static func list(_ width: Int, _ height: Int, _ device: MTLDevice) -> MTLBuffer { device.makeBuffer(length: 16 + width * height * 4, options: .storageModePrivate)! }

    /// Calls `draw` for every other pixel, fills in, then calls it for those left. It gets a way to start each of its passes.
    func encode(list: MTLBuffer, records: MTLBuffer, orbits: MTLBuffer, gathers: Bool, width: Int, height: Int, to encoder: MTLComputeCommandEncoder, draw: (Pixels, () -> Void) -> Void) {
        let one = MTLSize(width: 1, height: 1, depth: 1), square = MTLSize(width: 8, height: 8, depth: 1)
        draw(.everyOther) { encoder.dispatchThreads(MTLSize(width: (width + 1) / 2, height: (height + 1) / 2, depth: 1), threadsPerThreadgroup: square) }
        func count(_ starts: UInt32) { var starts = starts; encoder.setComputePipelineState(tally); encoder.setBytes(&starts, length: 4, index: 1); encoder.setBuffer(list, offset: 0, index: 9); encoder.dispatchThreads(one, threadsPerThreadgroup: one) }
        count(1)
        var gathers: UInt32 = gathers ? 1 : 0
        encoder.setComputePipelineState(fill); encoder.setBytes(&gathers, length: 4, index: 1); encoder.setBuffer(records, offset: 0, index: 4); encoder.setBuffer(orbits, offset: 0, index: 7); encoder.setBuffer(list, offset: 0, index: 9)
        encoder.dispatchThreads(MTLSize(width: width, height: height, depth: 1), threadsPerThreadgroup: square)
        count(0)
        draw(.listed) { encoder.dispatchThreadgroups(indirectBuffer: list, indirectBufferOffset: 4, threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1)) }
    }

    /// For every kernel that draws pixels: turns the place of its thread into a pixel. False for a thread with none.
    static let pick = """
    static bool picked(thread uint2& id, uint pixels, device const uint* list) {
        if (pixels == 1) id *= 2;
        else if (pixels == 2) { if (id.x >= list[0]) return false; const uint q = list[4 + id.x]; id = uint2(q & 0xffff, q >> 16); }
        return true;
    }
    """
    static let source = """
    kernel void tally(constant uint& starts [[buffer(1)]], device uint* list [[buffer(9)]]) {
        if (starts) list[0] = 0; else { list[1] = (list[0] + 63) / 64; list[2] = list[3] = 1; }
    }
    kernel void fillIn(constant Frame& f [[buffer(0)]], constant uint& gathers [[buffer(1)]], device Record* records [[buffer(4)]], device Paint* paints [[buffer(7)]],
                       device atomic_uint* list [[buffer(9)]], uint2 id [[thread_position_in_grid]]) {
        if (!((id.x | id.y) & 1)) return;
        const uint2 a = id & ~1u, b = a + (id & 1) * 2;
        if (all(b < f.size)) {
            const uint w = f.size.x, i = id.y * w + id.x; const uint4 k = uint4(a.y * w + a.x, a.y * w + b.x, b.y * w + a.x, b.y * w + b.x);
            Record r[4]; for (int j = 0; j < 4; ++j) r[j] = records[k[j]];
            bool same = r[0].owner == r[1].owner && r[0].owner == r[2].owner && r[0].owner == r[3].owner;
            if (same && r[0].owner == kNothing) { records[i] = r[0]; return; }
            if (same) {
                float3 n[4], whole = 0; float near = 1e9f, far = 0, dim = 1, bright = 0; for (int j = 0; j < 4; ++j) { n[j] = unpackNormal(r[j].normal); whole += n[j]; near = min(near, r[j].t); far = max(far, r[j].t); dim = min(dim, r[j].light); bright = max(bright, r[j].light); }
                whole = normalize(whole); same = far - near < 0.02f * near && bright - dim < (gathers ? 1.1f : 0.1f); for (int j = 0; j < 4; ++j) same = same && dot(n[j], whole) > 0.93f;
                Paint paint = {};
                if (same && gathers) {
                    Paint p[4]; for (int j = 0; j < 4; ++j) p[j] = paints[k[j]];
                    const half4 low = min(min(p[0].orbit, p[1].orbit), min(p[2].orbit, p[3].orbit)), high = max(max(p[0].orbit, p[1].orbit), max(p[2].orbit, p[3].orbit));
                    const half2 dark = min(min(p[0].shade, p[1].shade), min(p[2].shade, p[3].shade)), lit = max(max(p[0].shade, p[1].shade), max(p[2].shade, p[3].shade));
                    same = all(high - low < half4(0.04h, 0.04h, 0.04h, 0.2h)) && all(lit - dark < 0.2h);
                    paint.orbit = 0.25h * (p[0].orbit + p[1].orbit + p[2].orbit + p[3].orbit); paint.shade = 0.25h * (p[0].shade + p[1].shade + p[2].shade + p[3].shade);
                }
                if (same) {
                    records[i] = { 0.25f * (r[0].t + r[1].t + r[2].t + r[3].t), packNormal(whole), r[0].owner, 0.25f * (r[0].light + r[1].light + r[2].light + r[3].light) };
                    if (gathers) paints[i] = paint; return;
                }
            }
        }
        atomic_store_explicit(&list[4 + atomic_fetch_add_explicit(&list[0], 1, memory_order_relaxed)], id.x | id.y << 16, memory_order_relaxed);
    }
    """
}
