#include <metal_stdlib>
using namespace metal;

struct Vertex
{
    float4 position [[ position ]];
    float2 texCoords;
};

struct CscParams
{
    half3x3 matrix;
    half3 offsets;
    half2 chromaOffset;
    half bitnessScaleFactor;
};

constexpr sampler s(coord::normalized, address::clamp_to_edge, filter::linear);

vertex Vertex vs_draw(constant Vertex *vertices [[ buffer(0) ]], uint id [[ vertex_id ]])
{
    return vertices[id];
}

fragment half4 ps_draw_biplanar(Vertex v [[ stage_in ]],
                                constant CscParams &cscParams [[ buffer(0) ]],
                                texture2d<half> luminancePlane [[ texture(0) ]],
                                texture2d<half> chrominancePlane [[ texture(1) ]])
{
    float2 chromaOffset = float2(cscParams.chromaOffset) / float2(luminancePlane.get_width(),
                                                                  luminancePlane.get_height());
    half3 yuv = half3(luminancePlane.sample(s, v.texCoords).r,
                      chrominancePlane.sample(s, v.texCoords + chromaOffset).rg);
    yuv *= cscParams.bitnessScaleFactor;
    yuv -= cscParams.offsets;

    return half4(yuv * cscParams.matrix, 1.0h);
}

fragment half4 ps_draw_biplanar_420sim(Vertex v [[ stage_in ]],
                                       constant CscParams &cscParams [[ buffer(0) ]],
                                       texture2d<half> luminancePlane [[ texture(0) ]],
                                       texture2d<half> chrominancePlane [[ texture(1) ]])
{
    float2 lumaSize = float2(luminancePlane.get_width(), luminancePlane.get_height());
    float2 chromaSize = float2(chrominancePlane.get_width(), chrominancePlane.get_height());
    float2 chromaCoord = v.texCoords + float2(cscParams.chromaOffset) / lumaSize;

    float2 g = chromaCoord * (chromaSize * 0.5f) - 0.5f;
    float2 gi = floor(g);
    float2 gf = g - gi;

    half2 c00 = chrominancePlane.sample(s, (2.0f * (gi + float2(0.0f, 0.0f)) + 1.0f) / chromaSize).rg;
    half2 c10 = chrominancePlane.sample(s, (2.0f * (gi + float2(1.0f, 0.0f)) + 1.0f) / chromaSize).rg;
    half2 c01 = chrominancePlane.sample(s, (2.0f * (gi + float2(0.0f, 1.0f)) + 1.0f) / chromaSize).rg;
    half2 c11 = chrominancePlane.sample(s, (2.0f * (gi + float2(1.0f, 1.0f)) + 1.0f) / chromaSize).rg;
    half2 chroma = mix(mix(c00, c10, half(gf.x)), mix(c01, c11, half(gf.x)), half(gf.y));

    half3 yuv = half3(luminancePlane.sample(s, v.texCoords).r, chroma);
    yuv *= cscParams.bitnessScaleFactor;
    yuv -= cscParams.offsets;

    return half4(yuv * cscParams.matrix, 1.0h);
}

fragment half4 ps_draw_triplanar(Vertex v [[ stage_in ]],
                                 constant CscParams &cscParams [[ buffer(0) ]],
                                 texture2d<half> luminancePlane [[ texture(0) ]],
                                 texture2d<half> chrominancePlaneU [[ texture(1) ]],
                                 texture2d<half> chrominancePlaneV [[ texture(2) ]])
{
    float2 chromaOffset = float2(cscParams.chromaOffset) / float2(luminancePlane.get_width(),
                                                                  luminancePlane.get_height());
    half3 yuv = half3(luminancePlane.sample(s, v.texCoords).r,
                      chrominancePlaneU.sample(s, v.texCoords + chromaOffset).r,
                      chrominancePlaneV.sample(s, v.texCoords + chromaOffset).r);
    yuv *= cscParams.bitnessScaleFactor;
    yuv -= cscParams.offsets;

    return half4(yuv * cscParams.matrix, 1.0h);
}

fragment half4 ps_draw_rgb(Vertex v [[ stage_in ]],
                           texture2d<half> rgbTexture [[ texture(0) ]])
{
    return rgbTexture.sample(s, v.texCoords);
}

kernel void kernel_temporal_blend(texture2d<half, access::sample> prevTex [[texture(0)]],
                                  texture2d<half, access::sample> currTex [[texture(1)]],
                                  texture2d<half, access::write>  outTex  [[texture(2)]],
                                  constant float &blendWeight             [[buffer(0)]],
                                  uint2 gid                               [[thread_position_in_grid]])
{
    if (gid.x >= outTex.get_width() || gid.y >= outTex.get_height()) {
        return;
    }

    constexpr sampler sNearest(coord::pixel, address::clamp_to_edge, filter::nearest);
    float2 coord = float2(gid) + 0.5f;

    half4 cPrev = prevTex.sample(sNearest, coord);
    half4 cCurr = currTex.sample(sNearest, coord);

    half3 blended = mix(cPrev.rgb, cCurr.rgb, half(blendWeight));

    outTex.write(half4(blended, 1.0h), gid);
}

kernel void kernel_optical_flow_warp(texture2d<half, access::sample> prevTex   [[texture(0)]],
                                     texture2d<half, access::sample> currTex   [[texture(1)]],
                                     texture2d<float, access::sample> flowTex  [[texture(2)]],
                                     texture2d<half, access::write>  outTex    [[texture(3)]],
                                     constant float &blendWeight               [[buffer(0)]],
                                     uint2 gid                                [[thread_position_in_grid]])
{
    if (gid.x >= outTex.get_width() || gid.y >= outTex.get_height()) {
        return;
    }

    constexpr sampler sLinear(coord::normalized, address::clamp_to_edge, filter::linear);
    float2 normCoord = (float2(gid) + 0.5f) / float2(outTex.get_width(), outTex.get_height());

    float2 flowCoord = float2(normCoord.x, 1.0f - normCoord.y);
    float2 flowPixels = flowTex.sample(sLinear, flowCoord).xy;
    float2 flow = float2(flowPixels.x, -flowPixels.y) / float2(outTex.get_width(), outTex.get_height());

    float2 prevSampleCoord = normCoord - blendWeight * flow;
    float2 currSampleCoord = normCoord + (1.0f - blendWeight) * flow;

    half4 samplePrev = prevTex.sample(sLinear, prevSampleCoord);
    half4 sampleCurr = currTex.sample(sLinear, currSampleCoord);

    half3 interpolated = mix(samplePrev.rgb, sampleCurr.rgb, half(blendWeight));

    outTex.write(half4(interpolated, 1.0h), gid);
}

kernel void kernel_median_motion(texture2d<half, access::sample> blockMotion [[texture(0)]],
                                 texture2d<half, access::write>  filteredOut [[texture(1)]],
                                 uint2 gid                                   [[thread_position_in_grid]])
{
    if (gid.x >= filteredOut.get_width() || gid.y >= filteredOut.get_height()) {
        return;
    }

    constexpr sampler sNearest(coord::pixel, address::clamp_to_edge, filter::nearest);
    float2 center = float2(gid) + 0.5f;

    float2 vecs[9];
    int n = 0;
    for (int dy = -1; dy <= 1; dy++) {
        for (int dx = -1; dx <= 1; dx++) {
            vecs[n] = float2(blockMotion.sample(sNearest, center + float2(dx, dy)).xy);
            n++;
        }
    }

    float minTotalDist = 1e30f;
    int bestIdx = 0;
    for (int i = 0; i < 9; i++) {
        float totalDist = 0.0f;
        for (int j = 0; j < 9; j++) {
            float2 diff = abs(vecs[i] - vecs[j]);
            totalDist += diff.x + diff.y;
        }
        if (totalDist < minTotalDist) {
            minTotalDist = totalDist;
            bestIdx = i;
        }
    }

    filteredOut.write(half4(half2(vecs[bestIdx]), 0.0h, 0.0h), gid);
}

kernel void kernel_expand_motion(texture2d<half, access::sample> blockMotion [[texture(0)]],
                                 texture2d<half, access::write>  motionOut   [[texture(1)]],
                                 texture2d<half, access::sample> currTex     [[texture(2)]],
                                 texture2d<half, access::sample> prevTex     [[texture(3)]],
                                 texture2d<half, access::write>  uiOut       [[texture(4)]],
                                 texture2d<float, access::sample> calibMask  [[texture(5)]],
                                 constant float4 &params                     [[buffer(0)]],
                                 uint2 gid                                   [[thread_position_in_grid]])
{
    if (gid.x >= motionOut.get_width() || gid.y >= motionOut.get_height()) {
        return;
    }

    constexpr sampler sLinear(coord::normalized, address::clamp_to_edge, filter::linear);
    constexpr sampler sNearest(coord::pixel, address::clamp_to_edge, filter::nearest);

    float isCalibUI = calibMask.sample(sNearest, float2(gid) + 0.5f).r;
    if (isCalibUI > 0.5f) {
        half4 cCurr = currTex.read(gid);
        motionOut.write(half4(0.0h, 0.0h, 0.0h, 0.0h), gid);
        uiOut.write(half4(cCurr.rgb, 1.0h), gid);
        return;
    }

    float2 pos = (float2(gid) + 0.5f) * params.xy;
    float2 invDim = 1.0f / float2(currTex.get_width(), currTex.get_height());

    half4 cCurr = currTex.read(gid);

    float2 bCoordCenter = pos * params.zw - 0.5f;
    int2 b0 = int2(floor(bCoordCenter));
    int2 b1 = b0 + int2(1, 1);
    float2 f = bCoordCenter - float2(b0);

    int maxBx = (int)blockMotion.get_width() - 1;
    int maxBy = (int)blockMotion.get_height() - 1;
    half2 m00 = blockMotion.read(uint2(clamp(b0.x, 0, maxBx), clamp(b0.y, 0, maxBy))).xy;
    half2 m10 = blockMotion.read(uint2(clamp(b1.x, 0, maxBx), clamp(b0.y, 0, maxBy))).xy;
    half2 m01 = blockMotion.read(uint2(clamp(b0.x, 0, maxBx), clamp(b1.y, 0, maxBy))).xy;
    half2 m11 = blockMotion.read(uint2(clamp(b1.x, 0, maxBx), clamp(b1.y, 0, maxBy))).xy;

    half2 diffMax = max(max(abs(m00 - m10), abs(m00 - m01)), abs(m00 - m11));
    if (diffMax.x < 1.5h && diffMax.y < 1.5h) {
        half2 mvSmooth = mix(mix(m00, m10, half(f.x)), mix(m01, m11, half(f.x)), half(f.y));
        motionOut.write(half4(mvSmooth, 0.0h, 0.0h), gid);
        uiOut.write(half4(0.0h, 0.0h, 0.0h, 0.0h), gid);
        return;
    }

    half2 cands[5] = { m00, m10, m01, m11, half2(0.0h, 0.0h) };
    half2 bestMv = m00;
    float bestCost = 1e30f;

    for (int i = 0; i < 5; i++) {
        half2 mv = cands[i];

        float magSq = dot(float2(mv), float2(mv));
        if (magSq > 150.0f * 150.0f) {
            continue;
        }

        bool dup = false;
        for (int j = 0; j < i; j++) {
            if (cands[j].x == mv.x && cands[j].y == mv.y) {
                dup = true;
                break;
            }
        }
        if (dup) {
            continue;
        }

        float2 samplePos = (pos + float2(mv)) * invDim;
        half4 cPrev = prevTex.sample(sLinear, samplePos);
        half3 diff = abs(cCurr.rgb - cPrev.rgb);
        float photoErr = float(diff.r + diff.g + diff.b);

        float spatialPenalty = (i == 4) ? 0.02f : length(f - float2(i % 2, i / 2)) * 0.03f;
        float cost = photoErr + spatialPenalty;

        if (cost < bestCost) {
            bestCost = cost;
            bestMv = mv;
        }
    }

    motionOut.write(half4(bestMv, 0.0h, 0.0h), gid);
    uiOut.write(half4(0.0h, 0.0h, 0.0h, 0.0h), gid);
}

kernel void kernel_clear_accum(texture2d<half, access::write> minTex [[texture(0)]],
                               texture2d<half, access::write> maxTex [[texture(1)]],
                               uint2 gid                             [[thread_position_in_grid]])
{
    if (gid.x >= minTex.get_width() || gid.y >= minTex.get_height()) {
        return;
    }
    minTex.write(half4(1.0h, 1.0h, 1.0h, 1.0h), gid);
    maxTex.write(half4(0.0h, 0.0h, 0.0h, 0.0h), gid);
}

kernel void kernel_calibrate_ui(texture2d<half, access::sample>    currTex [[texture(0)]],
                                texture2d<half, access::read_write> minTex  [[texture(1)]],
                                texture2d<half, access::read_write> maxTex  [[texture(2)]],
                                uint2 gid                                   [[thread_position_in_grid]])
{
    uint width = minTex.get_width();
    uint height = minTex.get_height();
    if (gid.x >= width || gid.y >= height) {
        return;
    }

    constexpr sampler sClamp(coord::pixel, address::clamp_to_edge, filter::nearest);

    const half3 lumaCoeff = half3(0.299h, 0.587h, 0.114h);
    float2 center = float2(gid) + 0.5f;

    half l00 = dot(currTex.sample(sClamp, center + float2(-1.0f, -1.0f)).rgb, lumaCoeff);
    half l10 = dot(currTex.sample(sClamp, center + float2( 0.0f, -1.0f)).rgb, lumaCoeff);
    half l20 = dot(currTex.sample(sClamp, center + float2( 1.0f, -1.0f)).rgb, lumaCoeff);

    half l01 = dot(currTex.sample(sClamp, center + float2(-1.0f,  0.0f)).rgb, lumaCoeff);
    half l21 = dot(currTex.sample(sClamp, center + float2( 1.0f,  0.0f)).rgb, lumaCoeff);

    half l02 = dot(currTex.sample(sClamp, center + float2(-1.0f,  1.0f)).rgb, lumaCoeff);
    half l12 = dot(currTex.sample(sClamp, center + float2( 0.0f,  1.0f)).rgb, lumaCoeff);
    half l22 = dot(currTex.sample(sClamp, center + float2( 1.0f,  1.0f)).rgb, lumaCoeff);

    half gx = (l20 + 2.0h * l21 + l22) - (l00 + 2.0h * l01 + l02);
    half gy = (l02 + 2.0h * l12 + l22) - (l00 + 2.0h * l10 + l20);

    half edgeMag = clamp(sqrt(gx * gx + gy * gy) * 0.5h, 0.0h, 1.0h);

    half prevMin = minTex.read(gid).r;
    half prevMax = maxTex.read(gid).r;

    minTex.write(half4(min(prevMin, edgeMag)), gid);
    maxTex.write(half4(max(prevMax, edgeMag)), gid);
}

kernel void kernel_finalize_ui_mask(texture2d<half, access::read>   minTex   [[texture(0)]],
                                    texture2d<half, access::read>   maxTex   [[texture(1)]],
                                    texture2d<float, access::write> rawMask  [[texture(2)]],
                                    constant float &toleranceThreshold       [[buffer(0)]],
                                    uint2 gid                                [[thread_position_in_grid]])
{
    if (gid.x >= rawMask.get_width() || gid.y >= rawMask.get_height()) {
        return;
    }

    half persistentEdge = minTex.read(gid).r;

    if (float(persistentEdge) >= toleranceThreshold) {
        rawMask.write(float4(1.0f, 0.0f, 0.0f, 0.0f), gid);
    } else {
        rawMask.write(float4(0.0f, 0.0f, 0.0f, 0.0f), gid);
    }
}

kernel void kernel_preview_gui_overlay(texture2d<half, access::sample> srcTex  [[texture(0)]],
                                       texture2d<float, access::sample> maskTex [[texture(1)]],
                                       texture2d<half, access::write> dstTex   [[texture(2)]],
                                       uint2 gid                                [[thread_position_in_grid]])
{
    if (gid.x >= dstTex.get_width() || gid.y >= dstTex.get_height()) {
        return;
    }

    float isUI = maskTex.read(gid).r;
    if (isUI > 0.5f) {
        dstTex.write(half4(0.0h, 0.0h, 1.0h, 1.0h), gid);
    } else {
        dstTex.write(srcTex.read(gid), gid);
    }
}

kernel void kernel_calib_recording_indicator(texture2d<half, access::sample> srcTex [[texture(0)]],
                                             texture2d<half, access::write>  dstTex [[texture(1)]],
                                             constant int &sampleCount              [[buffer(0)]],
                                             uint2 gid                              [[thread_position_in_grid]])
{
    if (gid.x >= dstTex.get_width() || gid.y >= dstTex.get_height()) {
        return;
    }

    half4 col = srcTex.read(gid);

    if (gid.x >= 24 && gid.x <= 42 && gid.y >= 24 && gid.y <= 42) {
        col = half4(1.0h, 0.55h, 0.0h, 1.0h);
    }

    for (int i = 0; i < 5; i++) {
        uint xStart = 50 + (uint)i * 14;
        if (gid.x >= xStart && gid.x <= xStart + 8 && gid.y >= 28 && gid.y <= 38) {
            if (i < sampleCount) {
                col = half4(0.1h, 1.0h, 0.3h, 1.0h);
            } else {
                col = half4(0.35h, 0.35h, 0.35h, 1.0h);
            }
        }
    }

    dstTex.write(col, gid);
}

