// Nasty hack to avoid conflict between AVFoundation and
// libavutil both defining AVMediaType
#define AVMediaType AVMediaType_FFmpeg
#include "vt.h"
#include "pacer/pacer.h"
#undef AVMediaType

#include <SDL_syswm.h>
#include <Limelight.h>
#include "streaming/session.h"
#include "streaming/streamutils.h"
#include "path.h"

#import <Cocoa/Cocoa.h>
#import <VideoToolbox/VideoToolbox.h>
#import <AVFoundation/AVFoundation.h>
#import <dispatch/dispatch.h>
#import <Metal/Metal.h>
#import <MetalKit/MetalKit.h>
#import <MetalFX/MetalFX.h>
#import <Vision/Vision.h>
#include <atomic>
#include <vector>
#include <unordered_map>
#include <algorithm>
#include "settings/streamingpreferences.h"

extern "C" {
    #include <libavutil/pixdesc.h>
}

#include <QtGlobal>

#include <math.h>

struct CscParams
{
    simd_half3x3 matrix;
    simd_half3 offsets;
};

struct ParamBuffer
{
    CscParams cscParams;
    simd_half2 chromaOffset;
    simd_half1 bitnessScaleFactor;
};

struct Vertex
{
    simd_float4 position;
    simd_float2 texCoord;
};

#define MAX_VIDEO_PLANES 3

class VTMetalRenderer;
static VTMetalRenderer* s_ActiveMetalRenderer = nullptr;

void triggerMetalGuiCalibration(int tolerance);

@interface DisplayLinkDelegate : NSObject <CAMetalDisplayLinkDelegate>

- (id)initWithRenderer:(VTMetalRenderer *)renderer;

@end

class VTMetalRenderer : public VTBaseRenderer
{
public:
    VTMetalRenderer(bool hwAccel)
        : VTBaseRenderer(RendererType::VTMetal),
          m_HwAccel(hwAccel),
          m_Window(nullptr),
          m_HwContext(nullptr),
          m_MetalLayer(nullptr),
          m_MetalDisplayLink(nullptr),
          m_DisplayLinkThread(nullptr),
          m_DisplayLinkDelegate(nullptr),
          m_DisplayLinkStopping(false),
          m_LatestUnrenderedFrame(nullptr),
          m_FrameLock(SDL_CreateMutex()),
          m_FrameReady(SDL_CreateCond()),
          m_TextureCache(nullptr),
          m_CscParamsBuffer(nullptr),
          m_VideoVertexBuffer(nullptr),
          m_OverlayTextures{},
          m_OverlayLock(0),
          m_VideoPipelineState(nullptr),
          m_BiplanarVideoPipelineState(nullptr),
          m_Chroma420SimPipelineState(nullptr),
          m_VtCscParamsBuffer(nullptr),
          m_OverlayPipelineState(nullptr),
          m_ShaderLibrary(nullptr),
          m_CommandQueue(nullptr),
          m_VTCommandQueue(nullptr),
          m_SwMappingTextures{},
          m_MetalView(nullptr),
          m_LastFrameWidth(-1),
          m_LastFrameHeight(-1),
          m_LastDrawableWidth(-1),
          m_LastDrawableHeight(-1),
          m_SpatialScaler(nullptr),
          m_VTSmallRgbTexture(nullptr),
          m_VTUpscaler(nullptr),
          m_VTUpscalerInWidth(0),
          m_VTUpscalerInHeight(0),
          m_VTUpscalerOutWidth(0),
          m_VTUpscalerOutHeight(0),
          m_IntermediateRgbTexture(nullptr),
          m_PrevFrameTexture(nullptr),
          m_CurrFrameTexture(nullptr),
          m_InterpFrameTexture(nullptr),
          m_VTInterpFrameTextureA(nullptr),
          m_VTInterpFrameTextureB(nullptr),
          m_VTInterpFrameTextureFront(nullptr),
          m_FlowTexture(nullptr),
          m_FlowTextureRef(nullptr),
          m_PrevFlowTextureRef(nullptr),
          m_FlowTextureLock(SDL_CreateMutex()),
          m_OpticalFlowQueue(nullptr),
          m_FlowComputeInFlight(false),
          m_FullscreenVertexBuffer(nullptr),
          m_BlendPipelineState(nullptr),
          m_WarpPipelineState(nullptr),
          m_PrevPixelBuffer(nullptr),
          m_CurrPixelBuffer(nullptr),
          m_PrevPixelBufferPTS(kCMTimeZero),
          m_CurrPixelBufferPTS(kCMTimeZero),
          m_VTPixelTransferSession(nullptr),
          m_VTHistoryPixelBufferPool(nullptr),
          m_VTHistoryPixelBufferFormat(0),
          m_VTHistoryPixelBufferWidth(-1),
          m_VTHistoryPixelBufferHeight(-1),
          m_VTHistoryPixelBufferUsesConfigAttrs(false),
          m_VTFrameProcessor(nullptr),
          m_VTFrameInterpolationConfig(nullptr),
          m_VTInterpolationOutputPool(nullptr),
          m_VTInterpolationLock(SDL_CreateMutex()),
          m_VTInterpolationWidth(-1),
          m_VTInterpolationHeight(-1),
          m_VTSessionSetupInFlight(false),
          m_VTInterpFrameValid(false),
          m_VTFrameCounter(0),
          m_VTPendingFrameIndex(0),
          m_VTCompletedFrameIndex(0),
          m_VTComputeInFlight(false),
          m_VTConsecutiveFailures(0),
          m_LastScalerInWidth(-1),
          m_LastScalerInHeight(-1),
          m_LastScalerOutWidth(-1),
          m_LastScalerOutHeight(-1),
          m_LastScalerFormat(MTLPixelFormatInvalid),
          m_RgbBlitPipelineState(nullptr),
          m_HistoryFrameCount(0),
          m_SubFrameIndex(0),
          m_StreamFps(30),
          m_DisplayFps(60),
          m_TotalRealFramesPresented(0),
          m_TotalInterpFramesPresented(0),
          m_DisplayFramesPresented(0),
          m_LastFpsTimestamp(0.0),
          m_LiveDisplayFps(0.0),
          m_FrameInterpolator(nullptr),
          m_MotionEstimationSession(nullptr),
          m_ExpandMotionPipelineState(nullptr),
          m_MedianMotionPipelineState(nullptr),
          m_FIBlockMotionTexture(nullptr),
          m_FIMotionTexture(nullptr),
          m_FIDepthTexture(nullptr),
          m_FIUITexture(nullptr),
          m_FIWidth(-1),
          m_FIHeight(-1),
          m_MEWidth(-1),
          m_MEHeight(-1),
          m_FISetupFailed(false),
          m_MESetupFailed(false),
          m_FIResetHistory(true),
          m_FrameGenNegotiated(false),
          m_FIWarmupFrames(0),
          m_FIMotionValid(false),
          m_FrameGenState(IFFmpegRenderer::FG_STATE_OFF),
          m_MEPrevPixelBuffer(nullptr),
          m_CalibState(CALIB_IDLE),
          m_CalibTolerance(5),
          m_CalibStartTime(0.0),
          m_CalibSampleCount(0),
          m_CalibMaskValid(false),
          m_CalibNeedsClear(false),
          m_CalibMinTexture(nullptr),
          m_CalibMaxTexture(nullptr),
          m_CalibRawMaskTexture(nullptr),
          m_CalibMaskTexture(nullptr),
          m_EmptyMaskTexture(nullptr),
          m_PreviewTexture(nullptr),
          m_ClearAccumPipelineState(nullptr),
          m_CalibrateUIPipelineState(nullptr),
          m_FinalizeUIMaskPipelineState(nullptr),
          m_PreviewGUIOverlayPipelineState(nullptr),
          m_CalibRecordingIndicatorPipelineState(nullptr)
    {
        s_ActiveMetalRenderer = this;
    }

    virtual ~VTMetalRenderer() override
    { @autoreleasepool {
        // Stop the display link and free associated state
        stopDisplayLink();

        if (m_CommandQueue != nullptr) {
            id<MTLCommandBuffer> drainBuffer = [m_CommandQueue commandBuffer];
            [drainBuffer commit];
            [drainBuffer waitUntilCompleted];
        }

        if (m_OpticalFlowQueue != nullptr) {
            dispatch_sync(m_OpticalFlowQueue, ^{});
            [m_OpticalFlowQueue release];
        }
        SDL_DestroyMutex(m_FlowTextureLock);

        av_frame_free(&m_LatestUnrenderedFrame);
        SDL_DestroyCond(m_FrameReady);
        SDL_DestroyMutex(m_FrameLock);

        if (m_HwContext != nullptr) {
            av_buffer_unref(&m_HwContext);
        }

        if (m_CscParamsBuffer != nullptr) {
            [m_CscParamsBuffer release];
        }

        if (m_VideoVertexBuffer != nullptr) {
            [m_VideoVertexBuffer release];
        }

        if (m_VideoPipelineState != nullptr) {
            [m_VideoPipelineState release];
        }

        if (m_Chroma420SimPipelineState != nullptr) {
            [m_Chroma420SimPipelineState release];
            m_Chroma420SimPipelineState = nullptr;
        }
        if (m_BiplanarVideoPipelineState != nullptr) {
            [m_BiplanarVideoPipelineState release];
        }

        if (m_VtCscParamsBuffer != nullptr) {
            [m_VtCscParamsBuffer release];
        }

        for (int i = 0; i < Overlay::OverlayMax; i++) {
            if (m_OverlayTextures[i] != nullptr) {
                [m_OverlayTextures[i] release];
            }
        }

        for (int i = 0; i < MAX_VIDEO_PLANES; i++) {
            if (m_SwMappingTextures[i] != nullptr) {
                [m_SwMappingTextures[i] release];
            }
        }

        if (m_OverlayPipelineState != nullptr) {
            [m_OverlayPipelineState release];
        }

        if (m_RgbBlitPipelineState != nullptr) {
            [m_RgbBlitPipelineState release];
        }

        if (m_ShaderLibrary != nullptr) {
            [m_ShaderLibrary release];
        }

        if (m_CommandQueue != nullptr) {
            [m_CommandQueue release];
        }

        if (m_VTCommandQueue != nullptr) {
            [m_VTCommandQueue release];
        }

        if (m_TextureCache != nullptr) {
            CFRelease(m_TextureCache);
        }

        if (m_VTSmallRgbTexture != nullptr) {
            [m_VTSmallRgbTexture release];
            m_VTSmallRgbTexture = nullptr;
        }
        if (m_VTUpscaler != nullptr) {
            [m_VTUpscaler release];
            m_VTUpscaler = nullptr;
        }
        if (m_SpatialScaler != nullptr) {
            [m_SpatialScaler release];
        }

        if (m_IntermediateRgbTexture != nullptr) {
            [m_IntermediateRgbTexture release];
        }

        if (m_PrevFrameTexture != nullptr) {
            [m_PrevFrameTexture release];
        }

        if (m_CurrFrameTexture != nullptr) {
            [m_CurrFrameTexture release];
        }

        if (m_InterpFrameTexture != nullptr) {
            [m_InterpFrameTexture release];
        }

        if (m_VTInterpFrameTextureA != nullptr) {
            [m_VTInterpFrameTextureA release];
        }
        if (m_VTInterpFrameTextureB != nullptr) {
            [m_VTInterpFrameTextureB release];
        }

        if (m_FlowTextureRef != nullptr) {
            CFRelease(m_FlowTextureRef);
        }
        if (m_PrevFlowTextureRef != nullptr) {
            CFRelease(m_PrevFlowTextureRef);
        }

        if (m_FullscreenVertexBuffer != nullptr) {
            [m_FullscreenVertexBuffer release];
        }

        if (m_BlendPipelineState != nullptr) {
            [m_BlendPipelineState release];
        }

        if (m_WarpPipelineState != nullptr) {
            [m_WarpPipelineState release];
        }

        if (m_PrevPixelBuffer != nullptr) {
            CVPixelBufferRelease(m_PrevPixelBuffer);
        }

        if (m_CurrPixelBuffer != nullptr) {
            CVPixelBufferRelease(m_CurrPixelBuffer);
        }

        if (@available(macOS 26.0, *)) {
            if (m_VTFrameProcessor != nil) {
                [m_VTFrameProcessor endSession];
                [m_VTFrameProcessor release];
            }
            if (m_VTFrameInterpolationConfig != nil) {
                [m_VTFrameInterpolationConfig release];
            }
        }
        if (m_VTInterpolationOutputPool != nullptr) {
            CVPixelBufferPoolRelease(m_VTInterpolationOutputPool);
        }
        if (m_VTHistoryPixelBufferPool != nullptr) {
            CVPixelBufferPoolRelease(m_VTHistoryPixelBufferPool);
        }
        if (m_VTPixelTransferSession != nullptr) {
            VTPixelTransferSessionInvalidate(m_VTPixelTransferSession);
            CFRelease(m_VTPixelTransferSession);
        }
        SDL_DestroyMutex(m_VTInterpolationLock);

        if (@available(macOS 26.0, *)) {
            if (m_FrameInterpolator != nil) {
                [m_FrameInterpolator release];
            }
            if (m_MotionEstimationSession != nullptr) {
                VTMotionEstimationSessionInvalidate(m_MotionEstimationSession);
                CFRelease(m_MotionEstimationSession);
            }
        }
        if (m_ExpandMotionPipelineState != nil) {
            [m_ExpandMotionPipelineState release];
        }
        if (m_MedianMotionPipelineState != nil) {
            [m_MedianMotionPipelineState release];
        }
        if (m_FIBlockMotionTexture != nil) {
            [m_FIBlockMotionTexture release];
        }
        if (m_FIMotionTexture != nil) {
            [m_FIMotionTexture release];
        }
        if (m_FIDepthTexture != nil) {
            [m_FIDepthTexture release];
        }
        if (m_FIUITexture != nil) {
            [m_FIUITexture release];
        }
        if (m_MEPrevPixelBuffer != nullptr) {
            CVPixelBufferRelease(m_MEPrevPixelBuffer);
        }

        if (s_ActiveMetalRenderer == this) {
            s_ActiveMetalRenderer = nullptr;
        }
        if (m_CalibMinTexture != nil) [m_CalibMinTexture release];
        if (m_CalibMaxTexture != nil) [m_CalibMaxTexture release];
        if (m_CalibRawMaskTexture != nil) [m_CalibRawMaskTexture release];
        if (m_CalibMaskTexture != nil) [m_CalibMaskTexture release];
        if (m_EmptyMaskTexture != nil) [m_EmptyMaskTexture release];
        if (m_PreviewTexture != nil) [m_PreviewTexture release];
        if (m_ClearAccumPipelineState != nil) [m_ClearAccumPipelineState release];
        if (m_CalibrateUIPipelineState != nil) [m_CalibrateUIPipelineState release];
        if (m_FinalizeUIMaskPipelineState != nil) [m_FinalizeUIMaskPipelineState release];
        if (m_PreviewGUIOverlayPipelineState != nil) [m_PreviewGUIOverlayPipelineState release];
        if (m_CalibRecordingIndicatorPipelineState != nil) [m_CalibRecordingIndicatorPipelineState release];

        if (m_MetalView != nullptr) {
            SDL_Metal_DestroyView(m_MetalView);
        }
    }}

    bool updateVideoRegionSizeForFrame(AVFrame* frame)
    {
        int drawableWidth, drawableHeight;
        SDL_Metal_GetDrawableSize(m_Window, &drawableWidth, &drawableHeight);

        // Check if anything has changed since the last vertex buffer upload
        if (m_VideoVertexBuffer &&
                frame->width == m_LastFrameWidth && frame->height == m_LastFrameHeight &&
                drawableWidth == m_LastDrawableWidth && drawableHeight == m_LastDrawableHeight) {
            // Nothing to do
            return true;
        }

        // Determine the correct scaled size for the video region
        SDL_Rect src, dst;
        src.x = src.y = 0;
        src.w = frame->width;
        src.h = frame->height;
        dst.x = dst.y = 0;
        dst.w = drawableWidth;
        dst.h = drawableHeight;
        StreamUtils::scaleSourceToDestinationSurface(&src, &dst);

        // Convert screen space to normalized device coordinates
        SDL_FRect renderRect;
        StreamUtils::screenSpaceToNormalizedDeviceCoords(&dst, &renderRect, drawableWidth, drawableHeight);

        Vertex verts[] =
        {
            { { renderRect.x, renderRect.y, 0.0f, 1.0f }, { 0.0f, 1.0f } },
            { { renderRect.x, renderRect.y+renderRect.h, 0.0f, 1.0f }, { 0.0f, 0} },
            { { renderRect.x+renderRect.w, renderRect.y, 0.0f, 1.0f }, { 1.0f, 1.0f} },
            { { renderRect.x+renderRect.w, renderRect.y+renderRect.h, 0.0f, 1.0f }, { 1.0f, 0} },
        };

        [m_VideoVertexBuffer release];
        auto bufferOptions = MTLCPUCacheModeWriteCombined | MTLResourceStorageModeManaged;
        m_VideoVertexBuffer = [m_MetalLayer.device newBufferWithBytes:verts length:sizeof(verts) options:bufferOptions];
        if (!m_VideoVertexBuffer) {
            SDL_LogError(SDL_LOG_CATEGORY_APPLICATION,
                         "Failed to create video vertex buffer");
            return false;
        }

        m_LastFrameWidth = frame->width;
        m_LastFrameHeight = frame->height;
        m_LastDrawableWidth = drawableWidth;
        m_LastDrawableHeight = drawableHeight;

        return true;
    }

    int getFramePlaneCount(AVFrame* frame)
    {
        if (frame->format == AV_PIX_FMT_VIDEOTOOLBOX) {
            return CVPixelBufferGetPlaneCount((CVPixelBufferRef)frame->data[3]);
        }
        else {
            return av_pix_fmt_count_planes((AVPixelFormat)frame->format);
        }
    }

    int getBitnessScaleFactor(AVFrame* frame)
    {
        if (frame->format == AV_PIX_FMT_VIDEOTOOLBOX) {
            // VideoToolbox frames never require scaling
            return 1;
        }
        else {
            const AVPixFmtDescriptor* formatDesc = av_pix_fmt_desc_get((AVPixelFormat)frame->format);
            if (!formatDesc) {
                // This shouldn't be possible but handle it anyway
                SDL_assert(formatDesc);
                return 1;
            }

            // This assumes plane 0 is exclusively the Y component
            SDL_assert(formatDesc->comp[0].step == 1 || formatDesc->comp[0].step == 2);
            return pow(2, (formatDesc->comp[0].step * 8) - formatDesc->comp[0].depth);
        }
    }

    bool updateColorSpaceForFrame(AVFrame* frame)
    {
        if (!hasFrameFormatChanged(frame) && !m_HdrMetadataChanged) {
            return true;
        }

        int colorspace = getFrameColorspace(frame);
        CGColorSpaceRef newColorSpace;
        ParamBuffer paramBuffer;

        // Stop the display link before changing the Metal layer
        stopDisplayLink();

        switch (colorspace) {
        case COLORSPACE_REC_709:
            m_MetalLayer.colorspace = newColorSpace = CGColorSpaceCreateWithName(kCGColorSpaceITUR_709);
            m_MetalLayer.pixelFormat = MTLPixelFormatBGRA8Unorm;
            break;
        case COLORSPACE_REC_2020:
            m_MetalLayer.pixelFormat = MTLPixelFormatBGR10A2Unorm;
            if (frame->color_trc == AVCOL_TRC_SMPTE2084) {
                // https://developer.apple.com/documentation/metal/hdr_content/using_color_spaces_to_display_hdr_content
                m_MetalLayer.colorspace = newColorSpace = CGColorSpaceCreateWithName(kCGColorSpaceITUR_2100_PQ);
            }
            else {
                m_MetalLayer.colorspace = newColorSpace = CGColorSpaceCreateWithName(kCGColorSpaceITUR_2020);
            }
            break;
        default:
        case COLORSPACE_REC_601:
            m_MetalLayer.colorspace = newColorSpace = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
            m_MetalLayer.pixelFormat = MTLPixelFormatBGRA8Unorm;
            break;
        }

        std::array<float, 9> cscMatrix;
        std::array<float, 3> yuvOffsets;
        std::array<float, 2> chromaOffset;
        getFramePremultipliedCscConstants(frame, cscMatrix, yuvOffsets);
        getFrameChromaCositingOffsets(frame, chromaOffset);

        paramBuffer.cscParams.matrix = simd_matrix(simd_make_half3(cscMatrix[0], cscMatrix[3], cscMatrix[6]),
                                                   simd_make_half3(cscMatrix[1], cscMatrix[4], cscMatrix[7]),
                                                   simd_make_half3(cscMatrix[2], cscMatrix[5], cscMatrix[8]));
        paramBuffer.cscParams.offsets = simd_make_half3(yuvOffsets[0],
                                                        yuvOffsets[1],
                                                        yuvOffsets[2]);
        paramBuffer.chromaOffset = simd_make_half2(chromaOffset[0],
                                                   chromaOffset[1]);

        // Set the EDR metadata for HDR10 to enable OS tonemapping
        if (frame->color_trc == AVCOL_TRC_SMPTE2084 && m_MasteringDisplayColorVolume != nullptr) {
            m_MetalLayer.EDRMetadata = [CAEDRMetadata HDR10MetadataWithDisplayInfo:(__bridge NSData*)m_MasteringDisplayColorVolume
                                                                       contentInfo:(__bridge NSData*)m_ContentLightLevelInfo
                                                                opticalOutputScale:203.0];
        }
        else {
            m_MetalLayer.EDRMetadata = nullptr;
        }

        paramBuffer.bitnessScaleFactor = getBitnessScaleFactor(frame);

        // The CAMetalLayer retains the CGColorSpace
        CGColorSpaceRelease(newColorSpace);

        // Create the new colorspace parameter buffer for our fragment shader
        [m_CscParamsBuffer release];
        auto bufferOptions = MTLCPUCacheModeWriteCombined | MTLResourceStorageModeManaged;
        m_CscParamsBuffer = [m_MetalLayer.device newBufferWithBytes:(void*)&paramBuffer length:sizeof(paramBuffer) options:bufferOptions];
        if (!m_CscParamsBuffer) {
            SDL_LogError(SDL_LOG_CATEGORY_APPLICATION,
                         "Failed to create CSC parameters buffer");
            return false;
        }

        int planes = getFramePlaneCount(frame);
        SDL_assert(planes == 2 || planes == 3);

        MTLRenderPipelineDescriptor *pipelineDesc = [[MTLRenderPipelineDescriptor new] autorelease];
        pipelineDesc.vertexFunction = [[m_ShaderLibrary newFunctionWithName:@"vs_draw"] autorelease];
        pipelineDesc.fragmentFunction = [[m_ShaderLibrary newFunctionWithName:planes == 2 ? @"ps_draw_biplanar" : @"ps_draw_triplanar"] autorelease];
        pipelineDesc.colorAttachments[0].pixelFormat = m_MetalLayer.pixelFormat;
        [m_VideoPipelineState release];
        m_VideoPipelineState = [m_MetalLayer.device newRenderPipelineStateWithDescriptor:pipelineDesc error:nullptr];
        if (!m_VideoPipelineState) {
            SDL_LogError(SDL_LOG_CATEGORY_APPLICATION,
                         "Failed to create video pipeline state");
            return false;
        }

        MTLRenderPipelineDescriptor *biplanarPipelineDesc = [[MTLRenderPipelineDescriptor new] autorelease];
        biplanarPipelineDesc.vertexFunction = [[m_ShaderLibrary newFunctionWithName:@"vs_draw"] autorelease];
        biplanarPipelineDesc.fragmentFunction = [[m_ShaderLibrary newFunctionWithName:@"ps_draw_biplanar"] autorelease];
        biplanarPipelineDesc.colorAttachments[0].pixelFormat = m_MetalLayer.pixelFormat;
        [m_BiplanarVideoPipelineState release];
        m_BiplanarVideoPipelineState = [m_MetalLayer.device newRenderPipelineStateWithDescriptor:biplanarPipelineDesc error:nullptr];

        MTLRenderPipelineDescriptor *chroma420Desc = [[MTLRenderPipelineDescriptor new] autorelease];
        chroma420Desc.vertexFunction = [[m_ShaderLibrary newFunctionWithName:@"vs_draw"] autorelease];
        chroma420Desc.fragmentFunction = [[m_ShaderLibrary newFunctionWithName:@"ps_draw_biplanar_420sim"] autorelease];
        chroma420Desc.colorAttachments[0].pixelFormat = m_MetalLayer.pixelFormat;
        [m_Chroma420SimPipelineState release];
        m_Chroma420SimPipelineState = [m_MetalLayer.device newRenderPipelineStateWithDescriptor:chroma420Desc error:nullptr];

        ParamBuffer vtParamBuffer = {};
        float vtYScale = 255.0f / (235.0f - 16.0f);
        float vtUvScale = 255.0f / (240.0f - 16.0f);
        static const std::array<float, 9> k_CscMatrix_Bt709 = {
            1.0f, 1.0f, 1.0f,
            0.0f, -0.1873f, 1.8556f,
            1.5748f, -0.4681f, 0.0f,
        };
        std::array<float, 9> vtM = k_CscMatrix_Bt709;
        for (int i = 0; i < 3; i++) vtM[i] *= vtYScale;
        for (int i = 3; i < 9; i++) vtM[i] *= vtUvScale;

        vtParamBuffer.cscParams.matrix = simd_matrix(simd_make_half3(vtM[0], vtM[3], vtM[6]),
                                                    simd_make_half3(vtM[1], vtM[4], vtM[7]),
                                                    simd_make_half3(vtM[2], vtM[5], vtM[8]));
        vtParamBuffer.cscParams.offsets = simd_make_half3(16.0f / 255.0f, 128.0f / 255.0f, 128.0f / 255.0f);
        vtParamBuffer.chromaOffset = simd_make_half2(0.0f, 0.0f);
        vtParamBuffer.bitnessScaleFactor = 1.0f;

        [m_VtCscParamsBuffer release];
        m_VtCscParamsBuffer = [m_MetalLayer.device newBufferWithBytes:(void*)&vtParamBuffer length:sizeof(vtParamBuffer) options:bufferOptions];

        pipelineDesc = [[MTLRenderPipelineDescriptor new] autorelease];
        pipelineDesc.vertexFunction = [[m_ShaderLibrary newFunctionWithName:@"vs_draw"] autorelease];
        pipelineDesc.fragmentFunction = [[m_ShaderLibrary newFunctionWithName:@"ps_draw_rgb"] autorelease];
        pipelineDesc.colorAttachments[0].pixelFormat = m_MetalLayer.pixelFormat;
        pipelineDesc.colorAttachments[0].blendingEnabled = YES;
        pipelineDesc.colorAttachments[0].rgbBlendOperation = MTLBlendOperationAdd;
        pipelineDesc.colorAttachments[0].alphaBlendOperation = MTLBlendOperationAdd;
        pipelineDesc.colorAttachments[0].sourceRGBBlendFactor = MTLBlendFactorSourceAlpha;
        pipelineDesc.colorAttachments[0].sourceAlphaBlendFactor = MTLBlendFactorSourceAlpha;
        pipelineDesc.colorAttachments[0].destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
        pipelineDesc.colorAttachments[0].destinationAlphaBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
        [m_OverlayPipelineState release];
        m_OverlayPipelineState = [m_MetalLayer.device newRenderPipelineStateWithDescriptor:pipelineDesc error:nullptr];
        if (!m_OverlayPipelineState) {
            SDL_LogError(SDL_LOG_CATEGORY_APPLICATION,
                         "Failed to create overlay pipeline state");
            return false;
        }

        pipelineDesc = [[MTLRenderPipelineDescriptor new] autorelease];
        pipelineDesc.vertexFunction = [[m_ShaderLibrary newFunctionWithName:@"vs_draw"] autorelease];
        pipelineDesc.fragmentFunction = [[m_ShaderLibrary newFunctionWithName:@"ps_draw_rgb"] autorelease];
        pipelineDesc.colorAttachments[0].pixelFormat = m_MetalLayer.pixelFormat;
        pipelineDesc.colorAttachments[0].blendingEnabled = NO;
        [m_RgbBlitPipelineState release];
        m_RgbBlitPipelineState = [m_MetalLayer.device newRenderPipelineStateWithDescriptor:pipelineDesc error:nullptr];
        if (!m_RgbBlitPipelineState) {
            SDL_LogError(SDL_LOG_CATEGORY_APPLICATION,
                         "Failed to create RGB blit pipeline state");
            return false;
        }

        m_HdrMetadataChanged = false;
        return true;
    }

    id<MTLTexture> mapPlaneForSoftwareFrame(AVFrame* frame, int planeIndex)
    {
        const AVPixFmtDescriptor* formatDesc = av_pix_fmt_desc_get((AVPixelFormat)frame->format);
        if (!formatDesc) {
            // This shouldn't be possible but handle it anyway
            SDL_assert(formatDesc);
            return nil;
        }

        SDL_assert(planeIndex < MAX_VIDEO_PLANES);

        NSUInteger planeWidth = planeIndex ? AV_CEIL_RSHIFT(frame->width, formatDesc->log2_chroma_w) : frame->width;
        NSUInteger planeHeight = planeIndex ? AV_CEIL_RSHIFT(frame->height, formatDesc->log2_chroma_h) : frame->height;

        // Recreate the texture if the plane size changes
        if (m_SwMappingTextures[planeIndex] && (m_SwMappingTextures[planeIndex].width != planeWidth ||
                                                m_SwMappingTextures[planeIndex].height != planeHeight)) {
            [m_SwMappingTextures[planeIndex] release];
            m_SwMappingTextures[planeIndex] = nil;
        }

        if (!m_SwMappingTextures[planeIndex]) {
            MTLPixelFormat metalFormat;

            switch (formatDesc->comp[planeIndex].step) {
            case 1:
                metalFormat = MTLPixelFormatR8Unorm;
                break;
            case 2:
                metalFormat = MTLPixelFormatR16Unorm;
                break;
            default:
                SDL_LogError(SDL_LOG_CATEGORY_APPLICATION,
                             "Unhandled plane step: %d (plane: %d)",
                             formatDesc->comp[planeIndex].step,
                             planeIndex);
                SDL_assert(false);
                return nil;
            }

            auto texDesc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:metalFormat
                                                                              width:planeWidth
                                                                             height:planeHeight
                                                                          mipmapped:NO];
            texDesc.cpuCacheMode = MTLCPUCacheModeWriteCombined;
            texDesc.storageMode = MTLStorageModeManaged;
            texDesc.usage = MTLTextureUsageShaderRead;

            m_SwMappingTextures[planeIndex] = [m_MetalLayer.device newTextureWithDescriptor:texDesc];
            if (!m_SwMappingTextures[planeIndex]) {
                SDL_LogError(SDL_LOG_CATEGORY_APPLICATION,
                             "Failed to allocate software frame texture");
                return nil;
            }
        }

        [m_SwMappingTextures[planeIndex] replaceRegion:MTLRegionMake2D(0, 0, planeWidth, planeHeight)
                                           mipmapLevel:0
                                             withBytes:frame->data[planeIndex]
                                           bytesPerRow:frame->linesize[planeIndex]];

        return m_SwMappingTextures[planeIndex];
    }

    bool createTexturesFromFrame(AVFrame* frame, std::array<CVMetalTextureRef, MAX_VIDEO_PLANES>& cvMetalTextures)
    {
        SDL_assert(frame->format == AV_PIX_FMT_VIDEOTOOLBOX);

        CVPixelBufferRef pixBuf = reinterpret_cast<CVPixelBufferRef>(frame->data[3]);
        size_t planes = getFramePlaneCount(frame);
        return createTexturesFromPixelBuffer(pixBuf, planes, cvMetalTextures);
    }

    bool createTexturesFromPixelBuffer(CVPixelBufferRef pixBuf, size_t planes, std::array<CVMetalTextureRef, MAX_VIDEO_PLANES>& cvMetalTextures)
    {
        // Create Metal textures for the planes of the CVPixelBuffer
        for (size_t i = 0; i < planes; i++) {
            MTLPixelFormat fmt;

            switch (CVPixelBufferGetPixelFormatType(pixBuf)) {
            case kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange:
            case kCVPixelFormatType_444YpCbCr8BiPlanarVideoRange:
            case kCVPixelFormatType_420YpCbCr8BiPlanarFullRange:
            case kCVPixelFormatType_444YpCbCr8BiPlanarFullRange:
                fmt = (i == 0) ? MTLPixelFormatR8Unorm : MTLPixelFormatRG8Unorm;
                break;

            case kCVPixelFormatType_420YpCbCr10BiPlanarFullRange:
            case kCVPixelFormatType_444YpCbCr10BiPlanarFullRange:
            case kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange:
            case kCVPixelFormatType_444YpCbCr10BiPlanarVideoRange:
                fmt = (i == 0) ? MTLPixelFormatR16Unorm : MTLPixelFormatRG16Unorm;
                break;

            default:
                SDL_LogError(SDL_LOG_CATEGORY_APPLICATION,
                             "Unknown pixel format: %x",
                             CVPixelBufferGetPixelFormatType(pixBuf));
                return false;
            }

            CVReturn err = CVMetalTextureCacheCreateTextureFromImage(kCFAllocatorDefault, m_TextureCache, pixBuf, nullptr, fmt,
                                                                     CVPixelBufferGetWidthOfPlane(pixBuf, i),
                                                                     CVPixelBufferGetHeightOfPlane(pixBuf, i),
                                                                     i,
                                                                     &cvMetalTextures[i]);
            if (err != kCVReturnSuccess) {
                for (size_t j = 0; j < i; j++) {
                    CFRelease(cvMetalTextures[j]);
                }
                SDL_LogError(SDL_LOG_CATEGORY_APPLICATION,
                             "CVMetalTextureCacheCreateTextureFromImage() failed: %d",
                             err);
                return false;
            }
        }

        return true;
    }

    bool testRenderFrame(AVFrame *frame) override
    { @autoreleasepool {
        if (frame->format == AV_PIX_FMT_VIDEOTOOLBOX) {
            std::array<CVMetalTextureRef, MAX_VIDEO_PLANES> cvMetalTextures;
            size_t planes = getFramePlaneCount(frame);
            SDL_assert(planes <= MAX_VIDEO_PLANES);

            // Test that we can actually create Metal textures from the CVPixelBufferRef
            if (!createTexturesFromFrame(frame, cvMetalTextures)) {
                return false;
            }

            for (size_t i = 0; i < planes; i++) {
                CFRelease(cvMetalTextures[i]);
            }
        }
        else {
            // Mapping software frames should always work
        }

        return true;
    }}

    bool setupMetalFX(int inputWidth, int inputHeight, int targetWidth, int targetHeight, MTLPixelFormat pixelFormat)
    {
        auto prefs = StreamingPreferences::get();
        bool needsMetalFx = prefs->enableMetalFx;

        if (m_IntermediateRgbTexture != nil &&
            m_LastScalerInWidth == inputWidth && m_LastScalerInHeight == inputHeight &&
            m_LastScalerOutWidth == targetWidth && m_LastScalerOutHeight == targetHeight &&
            m_LastScalerFormat == pixelFormat &&
            (!needsMetalFx || m_SpatialScaler != nil)) {
            return true;
        }

        if (m_SpatialScaler != nil) {
            [m_SpatialScaler release];
            m_SpatialScaler = nil;
        }

        if (m_IntermediateRgbTexture != nil) {
            [m_IntermediateRgbTexture release];
            m_IntermediateRgbTexture = nil;
        }

        if (m_PrevFrameTexture != nil) {
            [m_PrevFrameTexture release];
            m_PrevFrameTexture = nil;
        }

        if (m_CurrFrameTexture != nil) {
            [m_CurrFrameTexture release];
            m_CurrFrameTexture = nil;
        }

        if (m_InterpFrameTexture != nil) {
            [m_InterpFrameTexture release];
            m_InterpFrameTexture = nil;
        }

        if (m_VTInterpFrameTextureA != nil) {
            [m_VTInterpFrameTextureA release];
            m_VTInterpFrameTextureA = nil;
        }
        if (m_VTInterpFrameTextureB != nil) {
            [m_VTInterpFrameTextureB release];
            m_VTInterpFrameTextureB = nil;
        }
        SDL_LockMutex(m_VTInterpolationLock);
        m_VTInterpFrameTextureFront = nil;
        m_VTInterpFrameValid = false;
        m_VTCompletedFrameIndex = 0;
        SDL_UnlockMutex(m_VTInterpolationLock);

        m_HistoryFrameCount = 0;
        m_SubFrameIndex = 0;
        m_FIResetHistory = true;
        m_FIMotionValid = false;

        MTLTextureDescriptor *texDesc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:pixelFormat
                                                                                           width:inputWidth
                                                                                          height:inputHeight
                                                                                       mipmapped:NO];
        texDesc.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
        texDesc.storageMode = MTLStorageModePrivate;

        m_IntermediateRgbTexture = [m_MetalLayer.device newTextureWithDescriptor:texDesc];
        m_PrevFrameTexture = [m_MetalLayer.device newTextureWithDescriptor:texDesc];
        m_CurrFrameTexture = [m_MetalLayer.device newTextureWithDescriptor:texDesc];
        m_InterpFrameTexture = [m_MetalLayer.device newTextureWithDescriptor:texDesc];
        m_VTInterpFrameTextureA = [m_MetalLayer.device newTextureWithDescriptor:texDesc];
        m_VTInterpFrameTextureB = [m_MetalLayer.device newTextureWithDescriptor:texDesc];

        if (needsMetalFx && [MTLFXSpatialScalerDescriptor supportsDevice:m_MetalLayer.device]) {
            MTLFXSpatialScalerDescriptor *desc = [[MTLFXSpatialScalerDescriptor alloc] init];
            desc.inputWidth = inputWidth;
            desc.inputHeight = inputHeight;
            desc.outputWidth = targetWidth;
            desc.outputHeight = targetHeight;
            desc.colorTextureFormat = pixelFormat;
            desc.outputTextureFormat = pixelFormat;
            desc.colorProcessingMode = MTLFXSpatialScalerColorProcessingModePerceptual;

            m_SpatialScaler = [desc newSpatialScalerWithDevice:m_MetalLayer.device];
            [desc release];

            if (!m_SpatialScaler) {
                SDL_LogWarn(SDL_LOG_CATEGORY_APPLICATION, "Failed to create MTLFXSpatialScaler");
            }
        }

        m_LastScalerInWidth = inputWidth;
        m_LastScalerInHeight = inputHeight;
        m_LastScalerOutWidth = targetWidth;
        m_LastScalerOutHeight = targetHeight;
        m_LastScalerFormat = pixelFormat;

        SDL_LogInfo(SDL_LOG_CATEGORY_APPLICATION,
                    "Initialized frame buffers: %dx%d -> %dx%d (MetalFX: %s, PixelFormat: %lu)",
                    inputWidth, inputHeight, targetWidth, targetHeight,
                    (m_SpatialScaler != nil) ? "active" : "off",
                    (unsigned long)pixelFormat);
        return true;
    }

    void convertYuvToRgbTexture(AVFrame* frame, id<MTLTexture> targetTexture, id<MTLCommandBuffer> commandBuffer, const std::array<CVMetalTextureRef, MAX_VIDEO_PLANES>& cvMetalTextures, size_t planes)
    {
        if (frame->format == AV_PIX_FMT_VIDEOTOOLBOX) {
            convertPlanesToRgbTexture(cvMetalTextures, planes, targetTexture, commandBuffer);
            return;
        }

        auto renderPassDescriptor = [MTLRenderPassDescriptor renderPassDescriptor];
        renderPassDescriptor.colorAttachments[0].texture = targetTexture;
        renderPassDescriptor.colorAttachments[0].loadAction = MTLLoadActionClear;
        renderPassDescriptor.colorAttachments[0].clearColor = MTLClearColorMake(0.0, 0.0, 0.0, 0.0);
        renderPassDescriptor.colorAttachments[0].storeAction = MTLStoreActionStore;

        auto renderEncoder = [commandBuffer renderCommandEncoderWithDescriptor:renderPassDescriptor];
        [renderEncoder setRenderPipelineState:m_VideoPipelineState];

        for (size_t i = 0; i < planes; i++) {
            [renderEncoder setFragmentTexture:mapPlaneForSoftwareFrame(frame, i) atIndex:i];
        }

        [renderEncoder setFragmentBuffer:m_CscParamsBuffer offset:0 atIndex:0];
        [renderEncoder setVertexBuffer:m_FullscreenVertexBuffer offset:0 atIndex:0];
        [renderEncoder drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4];
        [renderEncoder endEncoding];
    }

    void convertPlanesToRgbTexture(const std::array<CVMetalTextureRef, MAX_VIDEO_PLANES>& cvMetalTextures, size_t planes, id<MTLTexture> targetTexture, id<MTLCommandBuffer> commandBuffer)
    {
        auto renderPassDescriptor = [MTLRenderPassDescriptor renderPassDescriptor];
        renderPassDescriptor.colorAttachments[0].texture = targetTexture;
        renderPassDescriptor.colorAttachments[0].loadAction = MTLLoadActionClear;
        renderPassDescriptor.colorAttachments[0].clearColor = MTLClearColorMake(0.0, 0.0, 0.0, 0.0);
        renderPassDescriptor.colorAttachments[0].storeAction = MTLStoreActionStore;

        id<MTLRenderPipelineState> pipelineState = m_VideoPipelineState;
        if (planes == 2 && m_Chroma420SimPipelineState != nil &&
            StreamingPreferences::get()->frameGenMode == StreamingPreferences::FG_MODE_VT_LOW_LATENCY) {
            id<MTLTexture> luma = CVMetalTextureGetTexture(cvMetalTextures[0]);
            id<MTLTexture> chroma = CVMetalTextureGetTexture(cvMetalTextures[1]);
            if (luma != nil && chroma != nil && chroma.width == luma.width) {
                pipelineState = m_Chroma420SimPipelineState;
            }
        }

        auto renderEncoder = [commandBuffer renderCommandEncoderWithDescriptor:renderPassDescriptor];
        [renderEncoder setRenderPipelineState:pipelineState];

        for (size_t i = 0; i < planes; i++) {
            [renderEncoder setFragmentTexture:CVMetalTextureGetTexture(cvMetalTextures[i]) atIndex:i];
        }

        [renderEncoder setFragmentBuffer:m_CscParamsBuffer offset:0 atIndex:0];
        [renderEncoder setVertexBuffer:m_FullscreenVertexBuffer offset:0 atIndex:0];
        [renderEncoder drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4];
        [renderEncoder endEncoding];
    }

    void renderOverlays(id<CAMetalDrawable> drawable, id<MTLCommandBuffer> commandBuffer)
    {
        bool hasAnyOverlay = false;
        for (int i = 0; i < Overlay::OverlayMax; i++) {
            if (m_OverlayTextures[i] != nullptr) {
                hasAnyOverlay = true;
                break;
            }
        }
        if (!hasAnyOverlay) return;

        auto renderPassDescriptor = [MTLRenderPassDescriptor renderPassDescriptor];
        renderPassDescriptor.colorAttachments[0].texture = drawable.texture;
        renderPassDescriptor.colorAttachments[0].loadAction = MTLLoadActionLoad;
        renderPassDescriptor.colorAttachments[0].storeAction = MTLStoreActionStore;

        auto renderEncoder = [commandBuffer renderCommandEncoderWithDescriptor:renderPassDescriptor];
        [renderEncoder setRenderPipelineState:m_OverlayPipelineState];

        for (int i = 0; i < Overlay::OverlayMax; i++) {
            id<MTLTexture> overlayTexture = nullptr;

            SDL_AtomicLock(&m_OverlayLock);
            overlayTexture = [m_OverlayTextures[i] retain];
            SDL_AtomicUnlock(&m_OverlayLock);

            if (overlayTexture) {
                SDL_FRect renderRect = {};
                if (i == Overlay::OverlayStatusUpdate) {
                    renderRect.x = 0;
                    renderRect.y = 0;
                }
                else if (i == Overlay::OverlayDebug) {
                    renderRect.x = 0;
                    renderRect.y = m_LastDrawableHeight - overlayTexture.height;
                }

                renderRect.w = overlayTexture.width;
                renderRect.h = overlayTexture.height;

                StreamUtils::screenSpaceToNormalizedDeviceCoords(&renderRect, m_LastDrawableWidth, m_LastDrawableHeight);

                Vertex verts[] =
                {
                    { { renderRect.x, renderRect.y, 0.0f, 1.0f }, { 0.0f, 1.0f } },
                    { { renderRect.x, renderRect.y+renderRect.h, 0.0f, 1.0f }, { 0.0f, 0} },
                    { { renderRect.x+renderRect.w, renderRect.y, 0.0f, 1.0f }, { 1.0f, 1.0f} },
                    { { renderRect.x+renderRect.w, renderRect.y+renderRect.h, 0.0f, 1.0f }, { 1.0f, 0} },
                };

                [renderEncoder setFragmentTexture:overlayTexture atIndex:0];
                [renderEncoder setVertexBytes:verts length:sizeof(verts) atIndex:0];
                [renderEncoder drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:SDL_arraysize(verts)];

                [overlayTexture release];
            }
        }
        [renderEncoder endEncoding];
    }

    void computeOpticalFlow(CVPixelBufferRef prevBuf, CVPixelBufferRef currBuf)
    {
        @autoreleasepool {
            VNImageRequestHandler *handler = [[VNImageRequestHandler alloc] initWithCVPixelBuffer:currBuf options:@{}];
            VNGenerateOpticalFlowRequest *flowRequest = [[VNGenerateOpticalFlowRequest alloc] initWithTargetedCVPixelBuffer:prevBuf options:@{}];
            flowRequest.computationAccuracy = VNGenerateOpticalFlowRequestComputationAccuracyLow;
            flowRequest.outputPixelFormat = kCVPixelFormatType_TwoComponent16Half;

            NSError *error = nil;
            [handler performRequests:@[flowRequest] error:&error];

            static int flowCallCnt = 0;
            static int flowRecreateCnt = 0;
            ++flowCallCnt;

            if (!error && flowRequest.results.count > 0) {
                VNPixelBufferObservation *observation = (VNPixelBufferObservation *)flowRequest.results.firstObject;
                CVPixelBufferRef flowPixelBuffer = observation.pixelBuffer;

                CVMetalTextureRef cvFlowTex = nullptr;
                CVReturn cvErr = CVMetalTextureCacheCreateTextureFromImage(kCFAllocatorDefault,
                                                                         m_TextureCache,
                                                                         flowPixelBuffer,
                                                                         nullptr,
                                                                         MTLPixelFormatRG16Float,
                                                                         CVPixelBufferGetWidth(flowPixelBuffer),
                                                                         CVPixelBufferGetHeight(flowPixelBuffer),
                                                                         0,
                                                                         &cvFlowTex);
                if (cvErr == kCVReturnSuccess && cvFlowTex) {
                    SDL_LockMutex(m_FlowTextureLock);
                    if (m_PrevFlowTextureRef != nullptr) {
                        CFRelease(m_PrevFlowTextureRef);
                    }
                    m_PrevFlowTextureRef = m_FlowTextureRef;
                    m_FlowTextureRef = cvFlowTex;
                    m_FlowTexture = CVMetalTextureGetTexture(m_FlowTextureRef);
                    SDL_UnlockMutex(m_FlowTextureLock);

                    ++flowRecreateCnt;
                    if ((flowCallCnt % 60) == 1) {
                        SDL_LogInfo(SDL_LOG_CATEGORY_APPLICATION,
                                    "[FG-DEBUG] computeOpticalFlow(): updated m_FlowTexture (recreate #%d, call #%d) size %lux%lu",
                                    flowRecreateCnt, flowCallCnt,
                                    (unsigned long)CVPixelBufferGetWidth(flowPixelBuffer), (unsigned long)CVPixelBufferGetHeight(flowPixelBuffer));
                    }
                } else {
                    SDL_LogWarn(SDL_LOG_CATEGORY_APPLICATION,
                                "[FG-DEBUG] computeOpticalFlow(): CVMetalTextureCacheCreateTextureFromImage failed cvErr=%d (call #%d)", cvErr, flowCallCnt);
                }
            } else if ((flowCallCnt % 60) == 0) {
                SDL_LogWarn(SDL_LOG_CATEGORY_APPLICATION,
                            "[FG-DEBUG] computeOpticalFlow(): call #%d failed - error=%s resultsCount=%lu",
                            flowCallCnt, error ? error.localizedDescription.UTF8String : "(none)", (unsigned long)flowRequest.results.count);
            }
            [flowRequest release];
            [handler release];
        }
    }

    static void vtInterpolationSize(int streamW, int streamH, int* outW, int* outH)
    {
        static const int kMaxAlignedPixels = 1280 * 720;
        auto align16 = [](int v) { return ((v + 15) / 16) * 16; };

        int w = streamW, h = streamH;
        if (align16(w) * align16(h) > kMaxAlignedPixels) {
            double scale = sqrt((double)kMaxAlignedPixels / ((double)align16(w) * align16(h)));
            w = std::max(64, ((int)(streamW * scale) / 16) * 16);
            h = std::max(64, ((int)(streamH * scale) / 16) * 16);
            while (align16(w) * align16(h) > kMaxAlignedPixels && w > 64 && h > 64) {
                w -= 16;
                h = std::max(64, ((int)(w * (double)streamH / streamW) / 16) * 16);
            }
        }
        *outW = w;
        *outH = h;
    }

    CVPixelBufferRef copyPixelBufferForHistory(CVPixelBufferRef sourceBuffer, int width, int height)
    {
        if (m_VTPixelTransferSession == nullptr) {
            OSStatus status = VTPixelTransferSessionCreate(kCFAllocatorDefault, &m_VTPixelTransferSession);
            if (status != noErr || m_VTPixelTransferSession == nullptr) {
                SDL_LogError(SDL_LOG_CATEGORY_APPLICATION, "VTPixelTransferSessionCreate failed: %d", (int)status);
                return nullptr;
            }
            VTSessionSetProperty(m_VTPixelTransferSession,
                                 kVTPixelTransferPropertyKey_ScalingMode,
                                 kVTScalingMode_Normal);
            VTSessionSetProperty(m_VTPixelTransferSession,
                                 kVTPixelTransferPropertyKey_DownsamplingMode,
                                 kVTDownsamplingMode_Average);
        }

        const OSType kVTInterpolationInputFormat = kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange;

        NSDictionary *configSourceAttrs = nil;
        if (@available(macOS 26.0, *)) {
            SDL_LockMutex(m_VTInterpolationLock);
            if (m_VTFrameInterpolationConfig != nil) {
                configSourceAttrs = m_VTFrameInterpolationConfig.sourcePixelBufferAttributes;
            }
            SDL_UnlockMutex(m_VTInterpolationLock);
        }
        bool wantConfigAttrs = (configSourceAttrs != nil);

        if (m_VTHistoryPixelBufferPool == nullptr || m_VTHistoryPixelBufferFormat != kVTInterpolationInputFormat ||
            m_VTHistoryPixelBufferWidth != width || m_VTHistoryPixelBufferHeight != height ||
            (wantConfigAttrs && !m_VTHistoryPixelBufferUsesConfigAttrs)) {
            if (m_VTHistoryPixelBufferPool != nullptr) {
                CVPixelBufferPoolRelease(m_VTHistoryPixelBufferPool);
                m_VTHistoryPixelBufferPool = nullptr;
            }

            NSDictionary *poolAttributes;
            NSMutableDictionary *attrs = nil;
            if (configSourceAttrs != nil) {
                attrs = [configSourceAttrs mutableCopy];
                attrs[(__bridge NSString *)kCVPixelBufferMetalCompatibilityKey] = @YES;
                attrs[(__bridge NSString *)kCVPixelBufferWidthKey] = @(width);
                attrs[(__bridge NSString *)kCVPixelBufferHeightKey] = @(height);
                poolAttributes = attrs;
            } else {
                poolAttributes = @{
                    (__bridge NSString *)kCVPixelBufferPixelFormatTypeKey: @(kVTInterpolationInputFormat),
                    (__bridge NSString *)kCVPixelBufferWidthKey: @(width),
                    (__bridge NSString *)kCVPixelBufferHeightKey: @(height),
                    (__bridge NSString *)kCVPixelBufferIOSurfacePropertiesKey: @{},
                    (__bridge NSString *)kCVPixelBufferMetalCompatibilityKey: @YES,
                };
            }
            SDL_LogInfo(SDL_LOG_CATEGORY_APPLICATION,
                        "[VT-DEBUG] (re)creating history pool, usingConfigAttrs=%d attrs=%s",
                        wantConfigAttrs, poolAttributes.description.UTF8String);
            CVReturn poolStatus = CVPixelBufferPoolCreate(kCFAllocatorDefault, nullptr,
                                                          (__bridge CFDictionaryRef)poolAttributes,
                                                          &m_VTHistoryPixelBufferPool);
            if (attrs != nil) {
                [attrs release];
            }
            if (poolStatus != kCVReturnSuccess || m_VTHistoryPixelBufferPool == nullptr) {
                SDL_LogError(SDL_LOG_CATEGORY_APPLICATION, "Failed to create VT history pixel buffer pool: %d", (int)poolStatus);
                return nullptr;
            }
            m_VTHistoryPixelBufferFormat = kVTInterpolationInputFormat;
            m_VTHistoryPixelBufferWidth = width;
            m_VTHistoryPixelBufferHeight = height;
            m_VTHistoryPixelBufferUsesConfigAttrs = wantConfigAttrs;
        }

        CVPixelBufferRef destBuffer = nullptr;
        CVReturn createStatus = CVPixelBufferPoolCreatePixelBuffer(kCFAllocatorDefault, m_VTHistoryPixelBufferPool, &destBuffer);
        if (createStatus != kCVReturnSuccess || destBuffer == nullptr) {
            SDL_LogWarn(SDL_LOG_CATEGORY_APPLICATION, "Failed to allocate VT history pixel buffer: %d", (int)createStatus);
            return nullptr;
        }

        OSStatus transferStatus = VTPixelTransferSessionTransferImage(m_VTPixelTransferSession, sourceBuffer, destBuffer);
        if (transferStatus != noErr) {
            SDL_LogWarn(SDL_LOG_CATEGORY_APPLICATION, "VTPixelTransferSessionTransferImage failed: %d", (int)transferStatus);
            CVPixelBufferRelease(destBuffer);
            return nullptr;
        }

        return destBuffer;
    }

    void ensureVTFrameInterpolationSetup(int width, int height) API_AVAILABLE(macos(26.0))
    {
        SDL_LockMutex(m_VTInterpolationLock);
        bool alreadyReady = (m_VTFrameProcessor != nil && m_VTInterpolationWidth == width && m_VTInterpolationHeight == height);
        SDL_UnlockMutex(m_VTInterpolationLock);
        if (alreadyReady) {
            return;
        }

        if (m_VTSessionSetupInFlight.exchange(true)) {
            return;
        }

        dispatch_async(m_OpticalFlowQueue, ^{
            VTLowLatencyFrameInterpolationConfiguration *configuration =
                [[VTLowLatencyFrameInterpolationConfiguration alloc] initWithFrameWidth:width
                                                                              frameHeight:height
                                                              numberOfInterpolatedFrames:1];
            VTFrameProcessor *processor = nil;
            CVPixelBufferPoolRef pool = nullptr;
            BOOL started = NO;
            NSError *error = nil;

            if (configuration != nil) {
                processor = [[VTFrameProcessor alloc] init];
                started = [processor startSessionWithConfiguration:configuration error:&error];
                if (started) {
                    NSDictionary *outputAttributes = configuration.destinationPixelBufferAttributes;
                    NSMutableDictionary *poolAttrs = [NSMutableDictionary dictionary];
                    if (outputAttributes != nil) {
                        [poolAttrs addEntriesFromDictionary:outputAttributes];
                    }
                    poolAttrs[(id)kCVPixelBufferWidthKey] = @(width);
                    poolAttrs[(id)kCVPixelBufferHeightKey] = @(height);
                    if (poolAttrs[(id)kCVPixelBufferIOSurfacePropertiesKey] == nil) {
                        poolAttrs[(id)kCVPixelBufferIOSurfacePropertiesKey] = @{};
                    }
                    if (poolAttrs[(id)kCVPixelBufferPixelFormatTypeKey] == nil) {
                        poolAttrs[(id)kCVPixelBufferPixelFormatTypeKey] = @(kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange);
                    }
                    CVReturn poolStatus = CVPixelBufferPoolCreate(kCFAllocatorDefault, nullptr,
                                                                  (__bridge CFDictionaryRef)poolAttrs, &pool);
                    if (poolStatus != kCVReturnSuccess || pool == nullptr) {
                        SDL_LogWarn(SDL_LOG_CATEGORY_APPLICATION,
                                    "Failed to create VT frame interpolation output pool: %d", (int)poolStatus);
                        [processor endSession];
                        started = NO;
                    }
                }
            }

            if (!started) {
                SDL_LogWarn(SDL_LOG_CATEGORY_APPLICATION,
                            "Failed to start VT frame interpolation session for %dx%d: %s",
                            width, height, error ? error.localizedDescription.UTF8String : "unknown");
                [processor release];
                [configuration release];
                m_VTSessionSetupInFlight.store(false);
                return;
            }

            SDL_LockMutex(m_VTInterpolationLock);
            VTFrameProcessor *oldProcessor = m_VTFrameProcessor;
            VTLowLatencyFrameInterpolationConfiguration *oldConfig = m_VTFrameInterpolationConfig;
            CVPixelBufferPoolRef oldPool = m_VTInterpolationOutputPool;
            m_VTFrameProcessor = processor;
            m_VTFrameInterpolationConfig = configuration;
            m_VTInterpolationOutputPool = pool;
            m_VTInterpolationWidth = width;
            m_VTInterpolationHeight = height;
            m_VTInterpFrameValid = false;
            m_VTCompletedFrameIndex = 0;
            SDL_UnlockMutex(m_VTInterpolationLock);

            if (oldProcessor != nil) {
                [oldProcessor endSession];
                [oldProcessor release];
            }
            [oldConfig release];
            if (oldPool != nullptr) {
                CVPixelBufferPoolRelease(oldPool);
            }

            SDL_LogInfo(SDL_LOG_CATEGORY_APPLICATION,
                        "VT frame interpolation session ready for %dx%d", width, height);
            SDL_LogInfo(SDL_LOG_CATEGORY_APPLICATION,
                        "[VT-DEBUG] frameSupportedPixelFormats=%s sourcePixelBufferAttributes=%s",
                        configuration.frameSupportedPixelFormats.description.UTF8String,
                        configuration.sourcePixelBufferAttributes.description.UTF8String);
            m_VTSessionSetupInFlight.store(false);
        });
    }

    bool dispatchVTFrameInterpolation(int width, int height, uint64_t frameIndex, int waitBudgetMs, float alpha = 0.5f) API_AVAILABLE(macos(26.0))
    {
        ensureVTFrameInterpolationSetup(width, height);

        if (m_PrevPixelBuffer == nullptr || m_CurrPixelBuffer == nullptr) {
            return false;
        }

        if (m_VTComputeInFlight.exchange(true)) {
            return false;
        }

        CVPixelBufferRef prevBufForTask = CVPixelBufferRetain(m_PrevPixelBuffer);
        CVPixelBufferRef currBufForTask = CVPixelBufferRetain(m_CurrPixelBuffer);
        CMTime prevPTS = m_PrevPixelBufferPTS;
        CMTime currPTS = m_CurrPixelBufferPTS;

        dispatch_semaphore_t sem = dispatch_semaphore_create(0);
        dispatch_retain(sem);
        dispatch_async(m_OpticalFlowQueue, ^{
            performVTFrameInterpolation(prevBufForTask, currBufForTask, prevPTS, currPTS, frameIndex, alpha);
            CVPixelBufferRelease(prevBufForTask);
            CVPixelBufferRelease(currBufForTask);
            m_VTComputeInFlight.store(false);
            dispatch_semaphore_signal(sem);
            dispatch_release(sem);
        });

        bool completed = false;
        if (waitBudgetMs > 0) {
            int timeoutMs = std::max(2, std::min(waitBudgetMs, 14));
            completed = dispatch_semaphore_wait(sem, dispatch_time(DISPATCH_TIME_NOW, timeoutMs * NSEC_PER_MSEC)) == 0;
        }
        dispatch_release(sem);

        return completed;
    }

    void startVTInterpolation(int streamW, int streamH, AVFrame* frame, float alpha) API_AVAILABLE(macos(26.0))
    {
        if (frame == nullptr || frame->format != AV_PIX_FMT_VIDEOTOOLBOX) {
            return;
        }
        CVPixelBufferRef currentPixelBuffer = reinterpret_cast<CVPixelBufferRef>(frame->data[3]);

        if (m_PrevPixelBuffer != nullptr) {
            CVPixelBufferRelease(m_PrevPixelBuffer);
        }
        m_PrevPixelBuffer = m_CurrPixelBuffer;
        m_PrevPixelBufferPTS = m_CurrPixelBufferPTS;
        int vtW = 0, vtH = 0;
        vtInterpolationSize(streamW, streamH, &vtW, &vtH);

        m_CurrPixelBuffer = copyPixelBufferForHistory(currentPixelBuffer, vtW, vtH);
        m_CurrPixelBufferPTS = CMTimeMakeWithSeconds(CACurrentMediaTime(), 90000);

        m_VTPendingFrameIndex = ++m_VTFrameCounter;
        dispatchVTFrameInterpolation(vtW, vtH, m_VTPendingFrameIndex, 0, alpha);
    }

    bool encodeVTInterpolatedFrame(id<MTLCommandBuffer> commandBuffer) API_AVAILABLE(macos(26.0))
    {
        SDL_LockMutex(m_VTInterpolationLock);
        bool ready = m_VTInterpFrameValid &&
                     (m_VTCompletedFrameIndex == m_VTPendingFrameIndex) &&
                     (m_VTInterpFrameTextureFront != nil);
        id<MTLTexture> front = m_VTInterpFrameTextureFront;
        SDL_UnlockMutex(m_VTInterpolationLock);

        if (!ready) {
            return false;
        }

        id<MTLBlitCommandEncoder> blit = [commandBuffer blitCommandEncoder];
        [blit copyFromTexture:front toTexture:m_InterpFrameTexture];
        [blit endEncoding];
        return true;
    }

    bool ensureVTUpscaler(int inWidth, int inHeight, int outWidth, int outHeight, MTLPixelFormat format)
    {
        if (m_VTUpscaler != nil && m_VTSmallRgbTexture != nil &&
            m_VTUpscalerInWidth == inWidth && m_VTUpscalerInHeight == inHeight &&
            m_VTUpscalerOutWidth == outWidth && m_VTUpscalerOutHeight == outHeight &&
            m_VTSmallRgbTexture.pixelFormat == format) {
            return true;
        }

        [m_VTSmallRgbTexture release];
        m_VTSmallRgbTexture = nil;
        [m_VTUpscaler release];
        m_VTUpscaler = nil;

        if (![MTLFXSpatialScalerDescriptor supportsDevice:m_MetalLayer.device]) {
            return false;
        }

        MTLTextureDescriptor *texDesc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format
                                                                                           width:inWidth
                                                                                          height:inHeight
                                                                                       mipmapped:NO];
        texDesc.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
        texDesc.storageMode = MTLStorageModePrivate;
        m_VTSmallRgbTexture = [m_MetalLayer.device newTextureWithDescriptor:texDesc];

        MTLFXSpatialScalerDescriptor *desc = [[MTLFXSpatialScalerDescriptor alloc] init];
        desc.inputWidth = inWidth;
        desc.inputHeight = inHeight;
        desc.outputWidth = outWidth;
        desc.outputHeight = outHeight;
        desc.colorTextureFormat = format;
        desc.outputTextureFormat = format;
        desc.colorProcessingMode = MTLFXSpatialScalerColorProcessingModePerceptual;
        m_VTUpscaler = [desc newSpatialScalerWithDevice:m_MetalLayer.device];
        [desc release];

        if (m_VTUpscaler == nil || m_VTSmallRgbTexture == nil) {
            [m_VTSmallRgbTexture release];
            m_VTSmallRgbTexture = nil;
            [m_VTUpscaler release];
            m_VTUpscaler = nil;
            return false;
        }

        m_VTUpscalerInWidth = inWidth;
        m_VTUpscalerInHeight = inHeight;
        m_VTUpscalerOutWidth = outWidth;
        m_VTUpscalerOutHeight = outHeight;
        SDL_LogInfo(SDL_LOG_CATEGORY_APPLICATION,
                    "Mode C upscaler: %dx%d -> %dx%d (MetalFX)", inWidth, inHeight, outWidth, outHeight);
        return true;
    }

    void performVTFrameInterpolation(CVPixelBufferRef prevBuf, CVPixelBufferRef currBuf, CMTime prevPTS, CMTime currPTS, uint64_t frameIndex, float alpha = 0.5f) API_AVAILABLE(macos(26.0))
    { @autoreleasepool {
        SDL_LockMutex(m_VTInterpolationLock);
        VTFrameProcessor *processor = m_VTFrameProcessor;
        CVPixelBufferPoolRef pool = m_VTInterpolationOutputPool;
        SDL_UnlockMutex(m_VTInterpolationLock);

        if (processor == nil || pool == nullptr) {
            return;
        }

        static const int kMaxConsecutiveFailures = 10;
        if (m_VTConsecutiveFailures >= kMaxConsecutiveFailures) {
            return;
        }

        CVPixelBufferRef destBuffer = nullptr;
        CVReturn createStatus = CVPixelBufferPoolCreatePixelBuffer(kCFAllocatorDefault, pool, &destBuffer);
        if (createStatus != kCVReturnSuccess || destBuffer == nullptr) {
            return;
        }

        {
            static int fmtLogCnt = 0;
            if ((++fmtLogCnt % 30) == 1) {
                SDL_LogInfo(SDL_LOG_CATEGORY_APPLICATION,
                            "[VT-DEBUG] prevBuf fmt=%u (%dx%d) currBuf fmt=%u (%dx%d) destBuf fmt=%u (%dx%d) prevIOSurface=%d currIOSurface=%d destIOSurface=%d",
                            (unsigned)CVPixelBufferGetPixelFormatType(prevBuf), (int)CVPixelBufferGetWidth(prevBuf), (int)CVPixelBufferGetHeight(prevBuf),
                            (unsigned)CVPixelBufferGetPixelFormatType(currBuf), (int)CVPixelBufferGetWidth(currBuf), (int)CVPixelBufferGetHeight(currBuf),
                            (unsigned)CVPixelBufferGetPixelFormatType(destBuffer), (int)CVPixelBufferGetWidth(destBuffer), (int)CVPixelBufferGetHeight(destBuffer),
                            CVPixelBufferGetIOSurface(prevBuf) != nullptr, CVPixelBufferGetIOSurface(currBuf) != nullptr, CVPixelBufferGetIOSurface(destBuffer) != nullptr);
            }
        }

        CMTime diff = CMTimeSubtract(currPTS, prevPTS);
        CMTime destinationPTS = CMTimeAdd(prevPTS, CMTimeMultiplyByFloat64(diff, alpha));
        VTFrameProcessorFrame *sourceFrame = [[[VTFrameProcessorFrame alloc] initWithBuffer:currBuf
                                                                       presentationTimeStamp:currPTS] autorelease];
        VTFrameProcessorFrame *previousFrame = [[[VTFrameProcessorFrame alloc] initWithBuffer:prevBuf
                                                                        presentationTimeStamp:prevPTS] autorelease];
        VTFrameProcessorFrame *destinationFrame = [[[VTFrameProcessorFrame alloc] initWithBuffer:destBuffer
                                                                            presentationTimeStamp:destinationPTS] autorelease];
        if (sourceFrame == nil || previousFrame == nil || destinationFrame == nil) {
            CVPixelBufferRelease(destBuffer);
            return;
        }

        NSError *error = nil;
        VTLowLatencyFrameInterpolationParameters *parameters =
            [[[VTLowLatencyFrameInterpolationParameters alloc] initWithSourceFrame:sourceFrame
                                                                       previousFrame:previousFrame
                                                                  interpolationPhase:@[@(alpha)]
                                                                   destinationFrames:@[destinationFrame]] autorelease];

        [sourceFrame retain];
        [previousFrame retain];
        [destinationFrame retain];
        [parameters retain];

        BOOL processed = parameters != nil && [processor processWithParameters:parameters error:&error];
        if (!processed) {
            m_VTConsecutiveFailures++;
            SDL_LogWarn(SDL_LOG_CATEGORY_APPLICATION,
                        "VT frame interpolation failed (%d/%d consecutive): %s | reason=%s userInfo=%s",
                        m_VTConsecutiveFailures, kMaxConsecutiveFailures,
                        error ? error.localizedDescription.UTF8String : "unknown",
                        (error && error.localizedFailureReason) ? error.localizedFailureReason.UTF8String : "(none)",
                        error ? error.userInfo.description.UTF8String : "(none)");
            if (m_VTConsecutiveFailures == kMaxConsecutiveFailures) {
                SDL_LogError(SDL_LOG_CATEGORY_APPLICATION,
                             "VT frame interpolation disabled for this session after %d consecutive failures",
                             kMaxConsecutiveFailures);
            }
            return;
        }
        m_VTConsecutiveFailures = 0;

        [sourceFrame release];
        [previousFrame release];
        [destinationFrame release];
        [parameters release];

        size_t planes = CVPixelBufferGetPlaneCount(destBuffer);
        if (planes == 0 || planes > MAX_VIDEO_PLANES) {
            CVPixelBufferRelease(destBuffer);
            return;
        }

        std::array<CVMetalTextureRef, MAX_VIDEO_PLANES> cvMetalTextures;
        if (!createTexturesFromPixelBuffer(destBuffer, planes, cvMetalTextures)) {
            CVPixelBufferRelease(destBuffer);
            return;
        }

        SDL_LockMutex(m_VTInterpolationLock);
        id<MTLTexture> backTexture = (m_VTInterpFrameTextureFront == m_VTInterpFrameTextureA) ? m_VTInterpFrameTextureB : m_VTInterpFrameTextureA;
        SDL_UnlockMutex(m_VTInterpolationLock);

        id<MTLTexture> rgbTarget = backTexture;
        int destW = (int)CVPixelBufferGetWidth(destBuffer);
        int destH = (int)CVPixelBufferGetHeight(destBuffer);
        if ((destW != (int)backTexture.width || destH != (int)backTexture.height) &&
            ensureVTUpscaler(destW, destH, (int)backTexture.width, (int)backTexture.height, backTexture.pixelFormat)) {
            rgbTarget = m_VTSmallRgbTexture;
        }

        id<MTLCommandBuffer> commandBuffer = [m_VTCommandQueue commandBuffer];
        auto renderPassDescriptor = [MTLRenderPassDescriptor renderPassDescriptor];
        renderPassDescriptor.colorAttachments[0].texture = rgbTarget;
        renderPassDescriptor.colorAttachments[0].loadAction = MTLLoadActionDontCare;
        renderPassDescriptor.colorAttachments[0].storeAction = MTLStoreActionStore;

        auto renderEncoder = [commandBuffer renderCommandEncoderWithDescriptor:renderPassDescriptor];
        [renderEncoder setRenderPipelineState:m_BiplanarVideoPipelineState ?: m_VideoPipelineState];

        for (size_t i = 0; i < planes; i++) {
            [renderEncoder setFragmentTexture:CVMetalTextureGetTexture(cvMetalTextures[i]) atIndex:i];
        }

        [renderEncoder setFragmentBuffer:m_VtCscParamsBuffer ?: m_CscParamsBuffer offset:0 atIndex:0];
        [renderEncoder setVertexBuffer:m_FullscreenVertexBuffer offset:0 atIndex:0];
        [renderEncoder drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4];
        [renderEncoder endEncoding];

        if (rgbTarget != backTexture) {
            m_VTUpscaler.colorTexture = m_VTSmallRgbTexture;
            m_VTUpscaler.outputTexture = backTexture;
            [m_VTUpscaler encodeToCommandBuffer:commandBuffer];
        }

        [commandBuffer commit];
        [commandBuffer waitUntilCompleted];

        for (size_t i = 0; i < planes; i++) {
            CFRelease(cvMetalTextures[i]);
        }
        CVPixelBufferRelease(destBuffer);

        SDL_LockMutex(m_VTInterpolationLock);
        m_VTInterpFrameTextureFront = backTexture;
        m_VTCompletedFrameIndex = frameIndex;
        m_VTInterpFrameValid = true;
        SDL_UnlockMutex(m_VTInterpolationLock);
    }}

    void presentRgbTexture(id<MTLTexture> rgbTexture, id<CAMetalDrawable> drawable, id<MTLCommandBuffer> commandBuffer)
    {
        auto prefs = StreamingPreferences::get();
        if (prefs->enableMetalFx && m_SpatialScaler != nil) {
            m_SpatialScaler.colorTexture = rgbTexture;
            m_SpatialScaler.outputTexture = drawable.texture;
            [m_SpatialScaler encodeToCommandBuffer:commandBuffer];
        }
        else if (m_RgbBlitPipelineState != nil && m_VideoVertexBuffer != nil) {
            auto renderPassDescriptor = [MTLRenderPassDescriptor renderPassDescriptor];
            renderPassDescriptor.colorAttachments[0].texture = drawable.texture;
            renderPassDescriptor.colorAttachments[0].loadAction = MTLLoadActionClear;
            renderPassDescriptor.colorAttachments[0].clearColor = MTLClearColorMake(0.0, 0.0, 0.0, 1.0);
            renderPassDescriptor.colorAttachments[0].storeAction = MTLStoreActionStore;

            auto renderEncoder = [commandBuffer renderCommandEncoderWithDescriptor:renderPassDescriptor];
            [renderEncoder setRenderPipelineState:m_RgbBlitPipelineState];
            [renderEncoder setFragmentTexture:rgbTexture atIndex:0];
            [renderEncoder setVertexBuffer:m_VideoVertexBuffer offset:0 atIndex:0];
            [renderEncoder drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4];
            [renderEncoder endEncoding];
        }

        renderOverlays(drawable, commandBuffer);
        [commandBuffer presentDrawable:drawable];
        [commandBuffer commit];
    }

    static constexpr int kMotionBlockSize = 16;

    bool ensureFrameInterpolator(int width, int height, MTLPixelFormat colorFormat) API_AVAILABLE(macos(26.0))
    {
        if (m_FrameInterpolator != nil && m_FIWidth == width && m_FIHeight == height &&
                m_FrameInterpolator.colorTextureFormat == colorFormat) {
            return true;
        }
        if (m_FISetupFailed && m_FIWidth == width && m_FIHeight == height) {
            return false;
        }

        if (m_FrameInterpolator != nil) {
            [m_FrameInterpolator release];
            m_FrameInterpolator = nil;
        }
        if (m_FIMotionTexture != nil) {
            [m_FIMotionTexture release];
            m_FIMotionTexture = nil;
        }
        if (m_FIDepthTexture != nil) {
            [m_FIDepthTexture release];
            m_FIDepthTexture = nil;
        }
        if (m_FIUITexture != nil) {
            [m_FIUITexture release];
            m_FIUITexture = nil;
        }
        m_FIWidth = width;
        m_FIHeight = height;
        m_FISetupFailed = true;
        m_FIResetHistory = true;
        m_FIMotionValid = false;

        id<MTLDevice> device = m_MetalLayer.device;
        if (m_ExpandMotionPipelineState == nil || ![MTLFXFrameInterpolatorDescriptor supportsDevice:device]) {
            SDL_LogWarn(SDL_LOG_CATEGORY_APPLICATION, "MetalFX frame interpolation is not supported on this device");
            return false;
        }

        int motionW = width;
        int motionH = height;

        MTLFXFrameInterpolatorDescriptor* desc = [[MTLFXFrameInterpolatorDescriptor alloc] init];
        desc.colorTextureFormat = colorFormat;
        desc.outputTextureFormat = colorFormat;
        desc.depthTextureFormat = MTLPixelFormatR16Float;
        desc.motionTextureFormat = MTLPixelFormatRG16Float;
        desc.uiTextureFormat = colorFormat;
        desc.inputWidth = motionW;
        desc.inputHeight = motionH;
        desc.outputWidth = width;
        desc.outputHeight = height;
        id<MTLFXFrameInterpolator> interpolator = [desc newFrameInterpolatorWithDevice:device];
        [desc release];
        if (interpolator == nil) {
            SDL_LogWarn(SDL_LOG_CATEGORY_APPLICATION,
                        "Failed to create MTLFXFrameInterpolator for %dx%d (format %lu)",
                        width, height, (unsigned long)colorFormat);
            return false;
        }

        MTLTextureDescriptor* motionDesc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRG16Float
                                                                                               width:motionW
                                                                                              height:motionH
                                                                                           mipmapped:NO];
        motionDesc.usage = interpolator.motionTextureUsage | MTLTextureUsageShaderWrite;
        motionDesc.storageMode = MTLStorageModePrivate;
        m_FIMotionTexture = [device newTextureWithDescriptor:motionDesc];

        MTLTextureDescriptor* depthDesc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR16Float
                                                                                              width:motionW
                                                                                             height:motionH
                                                                                          mipmapped:NO];
        depthDesc.usage = interpolator.depthTextureUsage;
        depthDesc.storageMode = MTLStorageModeShared;
        m_FIDepthTexture = [device newTextureWithDescriptor:depthDesc];

        MTLTextureDescriptor* uiDesc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:colorFormat
                                                                                          width:width
                                                                                         height:height
                                                                                      mipmapped:NO];
        uiDesc.usage = interpolator.uiTextureUsage | MTLTextureUsageShaderWrite;
        uiDesc.storageMode = MTLStorageModePrivate;
        m_FIUITexture = [device newTextureWithDescriptor:uiDesc];

        if (m_FIMotionTexture == nil || m_FIDepthTexture == nil || m_FIUITexture == nil) {
            SDL_LogWarn(SDL_LOG_CATEGORY_APPLICATION, "Failed to allocate MetalFX frame interpolation textures");
            if (m_FIUITexture != nil) {
                [m_FIUITexture release];
                m_FIUITexture = nil;
            }
            [interpolator release];
            return false;
        }

        std::vector<uint16_t> zeroDepth((size_t)motionW * motionH, 0);
        [m_FIDepthTexture replaceRegion:MTLRegionMake2D(0, 0, motionW, motionH)
                            mipmapLevel:0
                              withBytes:zeroDepth.data()
                            bytesPerRow:motionW * sizeof(uint16_t)];

        interpolator.motionTexture = m_FIMotionTexture;
        interpolator.depthTexture = m_FIDepthTexture;
        interpolator.uiTexture = m_FIUITexture;
        interpolator.uiTextureComposited = NO;
        interpolator.motionVectorScaleX = 1.0f;
        interpolator.motionVectorScaleY = 1.0f;
        interpolator.nearPlane = 0.1f;
        interpolator.farPlane = 1000.0f;
        interpolator.fieldOfView = 60.0f;
        interpolator.aspectRatio = (float)width / (float)height;
        interpolator.jitterOffsetX = 0.0f;
        interpolator.jitterOffsetY = 0.0f;

        m_FrameInterpolator = interpolator;
        m_FISetupFailed = false;

        SDL_LogInfo(SDL_LOG_CATEGORY_APPLICATION,
                    "MetalFX frame interpolator ready: color %dx%d, motion/depth %dx%d, ui %dx%d, format %lu",
                    width, height, motionW, motionH, width, height, (unsigned long)colorFormat);
        ensureCalibrationTextures(width, height, colorFormat);
        return true;
    }

    void ensureCalibrationTextures(int width, int height, MTLPixelFormat colorFormat)
    {
        id<MTLDevice> device = m_MetalLayer.device;
        if (device == nil) return;

        if (m_CalibMaskTexture == nil || (int)m_CalibMaskTexture.width != width || (int)m_CalibMaskTexture.height != height ||
                m_PreviewTexture == nil || m_PreviewTexture.pixelFormat != colorFormat) {
            if (m_CalibMaskTexture != nil) [m_CalibMaskTexture release];
            if (m_CalibRawMaskTexture != nil) [m_CalibRawMaskTexture release];
            if (m_CalibMinTexture != nil) [m_CalibMinTexture release];
            if (m_CalibMaxTexture != nil) [m_CalibMaxTexture release];
            if (m_EmptyMaskTexture != nil) [m_EmptyMaskTexture release];
            if (m_PreviewTexture != nil) [m_PreviewTexture release];

            MTLTextureDescriptor* maskDesc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR8Unorm
                                                                                                width:width
                                                                                               height:height
                                                                                            mipmapped:NO];
            maskDesc.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
            maskDesc.storageMode = MTLStorageModeShared;
            m_CalibMaskTexture = [device newTextureWithDescriptor:maskDesc];
            m_CalibRawMaskTexture = [device newTextureWithDescriptor:maskDesc];

            MTLTextureDescriptor* emptyDesc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR8Unorm
                                                                                                 width:width
                                                                                                height:height
                                                                                             mipmapped:NO];
            emptyDesc.usage = MTLTextureUsageShaderRead;
            emptyDesc.storageMode = MTLStorageModeShared;
            m_EmptyMaskTexture = [device newTextureWithDescriptor:emptyDesc];
            std::vector<uint8_t> zeros((size_t)width * height, 0);
            [m_EmptyMaskTexture replaceRegion:MTLRegionMake2D(0, 0, width, height)
                                  mipmapLevel:0
                                    withBytes:zeros.data()
                                  bytesPerRow:width];

            MTLTextureDescriptor* minMaxDesc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                                                  width:width
                                                                                                 height:height
                                                                                              mipmapped:NO];
            minMaxDesc.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
            minMaxDesc.storageMode = MTLStorageModePrivate;
            m_CalibMinTexture = [device newTextureWithDescriptor:minMaxDesc];
            m_CalibMaxTexture = [device newTextureWithDescriptor:minMaxDesc];

            MTLTextureDescriptor* prevDesc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:colorFormat
                                                                                               width:width
                                                                                              height:height
                                                                                           mipmapped:NO];
            prevDesc.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
            prevDesc.storageMode = MTLStorageModePrivate;
            m_PreviewTexture = [device newTextureWithDescriptor:prevDesc];

            m_CalibNeedsClear = true;
            m_CalibMaskValid = false;
        }
    }

    void startGuiCalibration(int tolerance)
    {
        m_CalibTolerance = std::clamp(tolerance, 0, 9);
        m_CalibStartTime = CACurrentMediaTime();
        m_CalibSampleCount = 0;
        m_CalibNeedsClear = true;
        m_CalibMaskValid = false;
        m_CalibState = CALIB_RECORDING;
        m_FIResetHistory = true;
        float thresh = 0.16f - (float)m_CalibTolerance.load() * (0.14f / 9.0f);
        SDL_LogInfo(SDL_LOG_CATEGORY_APPLICATION,
                    "GUI edge calibration initiated: 5.0s recording (1 sample/sec, total 5 samples) with tolerance %d (edge threshold %.3f)",
                    m_CalibTolerance.load(), thresh);
    }

    bool ensureMotionEstimation(int width, int height) API_AVAILABLE(macos(26.0))
    {
        if (m_MotionEstimationSession != nullptr && m_MEWidth == width && m_MEHeight == height) {
            return true;
        }
        if (m_MESetupFailed && m_MEWidth == width && m_MEHeight == height) {
            return false;
        }

        if (m_MotionEstimationSession != nullptr) {
            VTMotionEstimationSessionInvalidate(m_MotionEstimationSession);
            CFRelease(m_MotionEstimationSession);
            m_MotionEstimationSession = nullptr;
        }
        if (m_MEPrevPixelBuffer != nullptr) {
            CVPixelBufferRelease(m_MEPrevPixelBuffer);
            m_MEPrevPixelBuffer = nullptr;
        }
        m_MEWidth = width;
        m_MEHeight = height;
        m_MESetupFailed = true;

        NSDictionary* options = @{
            (__bridge id)kVTMotionEstimationSessionCreationOption_MotionVectorSize: @(kMotionBlockSize),
            (__bridge id)kVTMotionEstimationSessionCreationOption_UseMultiPassSearch: @YES,
            (__bridge id)kVTMotionEstimationSessionCreationOption_Label: @"Moonlight frame generation",
        };
        OSStatus status = VTMotionEstimationSessionCreate(kCFAllocatorDefault, (__bridge CFDictionaryRef)options,
                                                          width, height, &m_MotionEstimationSession);
        if (status != noErr || m_MotionEstimationSession == nullptr) {
            SDL_LogWarn(SDL_LOG_CATEGORY_APPLICATION,
                        "VTMotionEstimationSessionCreate() failed for %dx%d: %d",
                        width, height, (int)status);
            m_MotionEstimationSession = nullptr;
            return false;
        }

        VTSessionSetProperty(m_MotionEstimationSession, CFSTR("TrueMotion"), kCFBooleanTrue);
        m_MESetupFailed = false;
        SDL_LogInfo(SDL_LOG_CATEGORY_APPLICATION,
                    "Motion estimation session ready: %dx%d, %dx%d blocks",
                    width, height, kMotionBlockSize, kMotionBlockSize);
        return true;
    }

    CVPixelBufferRef estimateMotion(CVPixelBufferRef reference, CVPixelBufferRef current) API_AVAILABLE(macos(26.0))
    {
        __block CVPixelBufferRef result = nullptr;
        __block OSStatus handlerStatus = noErr;
        OSStatus status = VTMotionEstimationSessionEstimateMotionVectors(
            m_MotionEstimationSession, reference, current,
            kVTMotionEstimationFrameFlags_CurrentBufferWillBeNextReferenceBuffer, nullptr,
            ^(OSStatus outStatus, VTMotionEstimationInfoFlags, CFDictionaryRef, CVPixelBufferRef motionVectors) {
                handlerStatus = outStatus;
                if (outStatus == noErr && motionVectors != nullptr) {
                    result = CVPixelBufferRetain(motionVectors);
                }
            });
        if (status != noErr) {
            SDL_LogWarn(SDL_LOG_CATEGORY_APPLICATION, "VTMotionEstimationSessionEstimateMotionVectors() failed: %d", (int)status);
            return nullptr;
        }

        VTMotionEstimationSessionCompleteFrames(m_MotionEstimationSession);
        if (handlerStatus != noErr) {
            SDL_LogWarn(SDL_LOG_CATEGORY_APPLICATION, "Motion estimation failed: %d", (int)handlerStatus);
        }
        return result;
    }

    bool encodeMetalFxFrameInterpolation(id<MTLCommandBuffer> commandBuffer, int streamW, int streamH, AVFrame* frame) API_AVAILABLE(macos(26.0))
    {
        if (frame == nullptr || frame->format != AV_PIX_FMT_VIDEOTOOLBOX ||
            m_CurrFrameTexture == nil || m_PrevFrameTexture == nil) {
            m_FIResetHistory = true;
            return false;
        }
        CVPixelBufferRef current = reinterpret_cast<CVPixelBufferRef>(frame->data[3]);

        bool ready = ensureFrameInterpolator(streamW, streamH, m_CurrFrameTexture.pixelFormat) &&
                     ensureMotionEstimation(streamW, streamH);
        if (!ready) {
            m_FIResetHistory = true;
            return false;
        }

        CVPixelBufferRef currentCopy = copyPixelBufferForHistory(current, streamW, streamH);

        CVPixelBufferRef motionVectors = nullptr;
        if (currentCopy != nullptr && m_MEPrevPixelBuffer != nullptr) {
            CFTimeInterval start = CACurrentMediaTime();
            motionVectors = estimateMotion(m_MEPrevPixelBuffer, currentCopy);

            static int meLogCounter = 0;
            if ((++meLogCounter % 120) == 1) {
                SDL_LogInfo(SDL_LOG_CATEGORY_APPLICATION,
                            "[FG-DEBUG] motion estimation took %.2f ms",
                            (CACurrentMediaTime() - start) * 1000.0);
            }
        }

        if (m_MEPrevPixelBuffer != nullptr) {
            CVPixelBufferRelease(m_MEPrevPixelBuffer);
        }
        m_MEPrevPixelBuffer = currentCopy;

        if (motionVectors == nullptr) {
            if (!m_FIMotionValid || m_FIResetHistory) {
                m_FIResetHistory = true;
                return false;
            }
            encodeFrameInterpolator(commandBuffer);
            return true;
        }

        CVMetalTextureRef blockMotionRef = nullptr;
        CVReturn err = CVMetalTextureCacheCreateTextureFromImage(kCFAllocatorDefault, m_TextureCache, motionVectors, nullptr,
                                                                 MTLPixelFormatRG16Float,
                                                                 CVPixelBufferGetWidth(motionVectors),
                                                                 CVPixelBufferGetHeight(motionVectors),
                                                                 0, &blockMotionRef);
        if (err != kCVReturnSuccess) {
            SDL_LogWarn(SDL_LOG_CATEGORY_APPLICATION, "Failed to map motion vectors to a Metal texture: %d", err);
            CVPixelBufferRelease(motionVectors);
            m_FIResetHistory = true;
            return false;
        }

        float blockW = roundf((float)streamW / (float)CVPixelBufferGetWidth(motionVectors));
        float blockH = roundf((float)streamH / (float)CVPixelBufferGetHeight(motionVectors));
        if (blockW < 1.0f) blockW = kMotionBlockSize;
        if (blockH < 1.0f) blockH = kMotionBlockSize;

        float params[4] = {
            (float)streamW / (float)m_FIMotionTexture.width,
            (float)streamH / (float)m_FIMotionTexture.height,
            1.0f / blockW,
            1.0f / blockH,
        };
        id<MTLTexture> blockMotion = CVMetalTextureGetTexture(blockMotionRef);
        if (ensureBlockMotionTexture(blockMotion.width, blockMotion.height)) {
            id<MTLComputeCommandEncoder> medianEncoder = [commandBuffer computeCommandEncoder];
            [medianEncoder setComputePipelineState:m_MedianMotionPipelineState];
            [medianEncoder setTexture:blockMotion atIndex:0];
            [medianEncoder setTexture:m_FIBlockMotionTexture atIndex:1];
            [medianEncoder dispatchThreadgroups:MTLSizeMake((m_FIBlockMotionTexture.width + 7) / 8,
                                                            (m_FIBlockMotionTexture.height + 7) / 8, 1)
                          threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
            [medianEncoder endEncoding];
            blockMotion = m_FIBlockMotionTexture;
        }

        id<MTLComputeCommandEncoder> compEncoder = [commandBuffer computeCommandEncoder];
        [compEncoder setComputePipelineState:m_ExpandMotionPipelineState];
        [compEncoder setTexture:blockMotion atIndex:0];
        [compEncoder setTexture:m_FIMotionTexture atIndex:1];
        [compEncoder setTexture:m_CurrFrameTexture atIndex:2];
        [compEncoder setTexture:m_PrevFrameTexture atIndex:3];
        [compEncoder setTexture:m_FIUITexture atIndex:4];
        if (m_EmptyMaskTexture == nil) {
            ensureCalibrationTextures(m_FIMotionTexture.width, m_FIMotionTexture.height, m_CurrFrameTexture.pixelFormat);
        }
        id<MTLTexture> maskToBind = (m_CalibMaskValid && m_CalibMaskTexture != nil) ? m_CalibMaskTexture : m_EmptyMaskTexture;
        [compEncoder setTexture:maskToBind atIndex:5];
        [compEncoder setBytes:params length:sizeof(params) atIndex:0];
        MTLSize threadgroupSize = MTLSizeMake(16, 16, 1);
        MTLSize threadgroups = MTLSizeMake((m_FIMotionTexture.width + 15) / 16,
                                           (m_FIMotionTexture.height + 15) / 16, 1);
        [compEncoder dispatchThreadgroups:threadgroups threadsPerThreadgroup:threadgroupSize];
        [compEncoder endEncoding];

        [commandBuffer addCompletedHandler:^(id<MTLCommandBuffer>) {
            CFRelease(blockMotionRef);
            CVPixelBufferRelease(motionVectors);
        }];

        m_FIMotionValid = true;
        encodeFrameInterpolator(commandBuffer);
        return true;
    }

    bool ensureBlockMotionTexture(NSUInteger width, NSUInteger height)
    {
        if (m_MedianMotionPipelineState == nil) {
            return false;
        }
        if (m_FIBlockMotionTexture != nil &&
                m_FIBlockMotionTexture.width == width && m_FIBlockMotionTexture.height == height) {
            return true;
        }
        if (m_FIBlockMotionTexture != nil) {
            [m_FIBlockMotionTexture release];
            m_FIBlockMotionTexture = nil;
        }

        MTLTextureDescriptor* desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRG16Float
                                                                                        width:width
                                                                                       height:height
                                                                                    mipmapped:NO];
        desc.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
        desc.storageMode = MTLStorageModePrivate;
        m_FIBlockMotionTexture = [m_MetalLayer.device newTextureWithDescriptor:desc];
        return m_FIBlockMotionTexture != nil;
    }

    void refreshMotionReference(AVFrame* frame, int streamW, int streamH)
    {
        auto prefs = StreamingPreferences::get();
        if (prefs->frameGenMode != StreamingPreferences::FG_MODE_METALFX ||
                frame == nullptr || frame->format != AV_PIX_FMT_VIDEOTOOLBOX) {
            return;
        }
        if (@available(macOS 26.0, *)) {
            if (m_MotionEstimationSession == nullptr) {
                return;
            }
            CVPixelBufferRef current = reinterpret_cast<CVPixelBufferRef>(frame->data[3]);
            CVPixelBufferRef copy = copyPixelBufferForHistory(current, streamW, streamH);
            if (m_MEPrevPixelBuffer != nullptr) {
                CVPixelBufferRelease(m_MEPrevPixelBuffer);
            }
            m_MEPrevPixelBuffer = copy;
            m_FIResetHistory = true;
        }
    }

    void encodeFrameInterpolator(id<MTLCommandBuffer> commandBuffer) API_AVAILABLE(macos(26.0))
    {
        m_FrameInterpolator.colorTexture = m_CurrFrameTexture;
        m_FrameInterpolator.prevColorTexture = m_PrevFrameTexture;
        m_FrameInterpolator.outputTexture = m_InterpFrameTexture;
        m_FrameInterpolator.uiTexture = m_FIUITexture;
        m_FrameInterpolator.uiTextureComposited = NO;
        m_FrameInterpolator.deltaTime = 1.0f / (float)(m_StreamFps > 0 ? m_StreamFps : 30);
        m_FrameInterpolator.shouldResetHistory = m_FIResetHistory;
        [m_FrameInterpolator encodeToCommandBuffer:commandBuffer];

        if (m_FIResetHistory) {
            m_FIWarmupFrames = 2;
            m_FIResetHistory = false;
        }
        if (m_FIWarmupFrames > 0) {
            m_FIWarmupFrames--;
            m_FrameGenState = IFFmpegRenderer::FG_STATE_WARMUP;
        }
        else {
            m_FrameGenState = IFFmpegRenderer::FG_STATE_ACTIVE;
        }
    }

    void encodeBlend(id<MTLCommandBuffer> commandBuffer, float alpha)
    {
        if (m_BlendPipelineState == nil) {
            return;
        }
        id<MTLComputeCommandEncoder> compEncoder = [commandBuffer computeCommandEncoder];
        [compEncoder setComputePipelineState:m_BlendPipelineState];
        [compEncoder setTexture:m_PrevFrameTexture atIndex:0];
        [compEncoder setTexture:m_CurrFrameTexture atIndex:1];
        [compEncoder setTexture:m_InterpFrameTexture atIndex:2];
        [compEncoder setBytes:&alpha length:sizeof(float) atIndex:0];
        MTLSize threadgroupSize = MTLSizeMake(16, 16, 1);
        MTLSize threadgroups = MTLSizeMake((m_CurrFrameTexture.width + 15) / 16,
                                           (m_CurrFrameTexture.height + 15) / 16, 1);
        [compEncoder dispatchThreadgroups:threadgroups threadsPerThreadgroup:threadgroupSize];
        [compEncoder endEncoding];
    }

    void encodeInterpolation(id<MTLCommandBuffer> commandBuffer, int streamW, int streamH, AVFrame* frame, int remainingMs, float alpha)
    {
        auto prefs = StreamingPreferences::get();
        if (prefs->frameGenMode == StreamingPreferences::FG_MODE_METALFX) {
            if (frame == nullptr) {
                encodeBlend(commandBuffer, alpha);
                return;
            }
            bool generated = false;
            if (@available(macOS 26.0, *)) {
                generated = encodeMetalFxFrameInterpolation(commandBuffer, streamW, streamH, frame);
            }
            if (!generated) {
                m_FrameGenState = IFFmpegRenderer::FG_STATE_BLEND;
                encodeBlend(commandBuffer, alpha);
            }
            return;
        }

        if (prefs->frameGenMode == StreamingPreferences::FG_MODE_TEMPORAL_BLEND && m_BlendPipelineState != nil) {
            id<MTLComputeCommandEncoder> compEncoder = [commandBuffer computeCommandEncoder];
            [compEncoder setComputePipelineState:m_BlendPipelineState];
            [compEncoder setTexture:m_PrevFrameTexture atIndex:0];
            [compEncoder setTexture:m_CurrFrameTexture atIndex:1];
            [compEncoder setTexture:m_InterpFrameTexture atIndex:2];

            [compEncoder setBytes:&alpha length:sizeof(float) atIndex:0];

            MTLSize threadgroupSize = MTLSizeMake(16, 16, 1);
            MTLSize threadgroups = MTLSizeMake((m_CurrFrameTexture.width + 15) / 16,
                                               (m_CurrFrameTexture.height + 15) / 16, 1);
            [compEncoder dispatchThreadgroups:threadgroups threadsPerThreadgroup:threadgroupSize];
            [compEncoder endEncoding];
        }
        else if (prefs->frameGenMode == StreamingPreferences::FG_MODE_OPTICAL_FLOW) {
            SDL_LockMutex(m_FlowTextureLock);
            id<MTLTexture> flowTextureSnapshot = m_FlowTexture;
            SDL_UnlockMutex(m_FlowTextureLock);

            if (m_WarpPipelineState != nil && flowTextureSnapshot != nil) {
                id<MTLComputeCommandEncoder> compEncoder = [commandBuffer computeCommandEncoder];
                [compEncoder setComputePipelineState:m_WarpPipelineState];
                [compEncoder setTexture:m_PrevFrameTexture atIndex:0];
                [compEncoder setTexture:m_CurrFrameTexture atIndex:1];
                [compEncoder setTexture:flowTextureSnapshot atIndex:2];
                [compEncoder setTexture:m_InterpFrameTexture atIndex:3];
                [compEncoder setBytes:&alpha length:sizeof(float) atIndex:0];

                MTLSize threadgroupSize = MTLSizeMake(16, 16, 1);
                MTLSize threadgroups = MTLSizeMake((m_CurrFrameTexture.width + 15) / 16,
                                                   (m_CurrFrameTexture.height + 15) / 16, 1);
                [compEncoder dispatchThreadgroups:threadgroups threadsPerThreadgroup:threadgroupSize];
                [compEncoder endEncoding];
            } else if (m_BlendPipelineState != nil) {
                id<MTLComputeCommandEncoder> compEncoder = [commandBuffer computeCommandEncoder];
                [compEncoder setComputePipelineState:m_BlendPipelineState];
                [compEncoder setTexture:m_PrevFrameTexture atIndex:0];
                [compEncoder setTexture:m_CurrFrameTexture atIndex:1];
                [compEncoder setTexture:m_InterpFrameTexture atIndex:2];

                [compEncoder setBytes:&alpha length:sizeof(float) atIndex:0];

                MTLSize threadgroupSize = MTLSizeMake(16, 16, 1);
                MTLSize threadgroups = MTLSizeMake((m_CurrFrameTexture.width + 15) / 16,
                                                   (m_CurrFrameTexture.height + 15) / 16, 1);
                [compEncoder dispatchThreadgroups:threadgroups threadsPerThreadgroup:threadgroupSize];
                [compEncoder endEncoding];
            }

            if (frame != nullptr && frame->format == AV_PIX_FMT_VIDEOTOOLBOX) {
                CVPixelBufferRef currentPixelBuffer = reinterpret_cast<CVPixelBufferRef>(frame->data[3]);
                if (m_PrevPixelBuffer != nullptr && !m_FlowComputeInFlight.exchange(true)) {
                    CVPixelBufferRef prevBufForTask = CVPixelBufferRetain(m_PrevPixelBuffer);
                    CVPixelBufferRef currBufForTask = copyPixelBufferForHistory(currentPixelBuffer, streamW, streamH);
                    if (currBufForTask != nullptr) {
                        dispatch_async(m_OpticalFlowQueue, ^{
                            computeOpticalFlow(prevBufForTask, currBufForTask);
                            CVPixelBufferRelease(prevBufForTask);
                            CVPixelBufferRelease(currBufForTask);
                            m_FlowComputeInFlight.store(false);
                        });
                    } else {
                        CVPixelBufferRelease(prevBufForTask);
                        m_FlowComputeInFlight.store(false);
                    }
                }
                if (m_PrevPixelBuffer != nullptr) {
                    CVPixelBufferRelease(m_PrevPixelBuffer);
                }
                m_PrevPixelBuffer = copyPixelBufferForHistory(currentPixelBuffer, streamW, streamH);
            }
        }
    }

    void clusterGuiBoundingBoxes(int W, int H)
    {
        if (m_CalibRawMaskTexture == nil || m_CalibMaskTexture == nil) return;

        std::vector<uint8_t> rawMask((size_t)W * H);
        [m_CalibRawMaskTexture getBytes:rawMask.data()
                            bytesPerRow:W
                             fromRegion:MTLRegionMake2D(0, 0, W, H)
                            mipmapLevel:0];

        const int B = 8;
        int gw = (W + B - 1) / B;
        int gh = (H + B - 1) / B;
        int totalCells = gw * gh;

        struct GridCell {
            int count = 0;
            int minX = 999999, maxX = -1;
            int minY = 999999, maxY = -1;
        };
        std::vector<GridCell> cells(totalCells);

        for (int y = 0; y < H; y++) {
            int gy = y / B;
            const uint8_t* row = &rawMask[(size_t)y * W];
            for (int x = 0; x < W; x++) {
                if (row[x] > 128) {
                    int gx = x / B;
                    GridCell& c = cells[gy * gw + gx];
                    c.count++;
                    if (x < c.minX) c.minX = x;
                    if (x > c.maxX) c.maxX = x;
                    if (y < c.minY) c.minY = y;
                    if (y > c.maxY) c.maxY = y;
                }
            }
        }

        std::vector<int> parent(totalCells);
        for (int i = 0; i < totalCells; i++) parent[i] = i;

        auto findRoot = [&](auto& self, int i) -> int {
            if (parent[i] == i) return i;
            return parent[i] = self(self, parent[i]);
        };
        auto unionCells = [&](int a, int b) {
            int rootA = findRoot(findRoot, a);
            int rootB = findRoot(findRoot, b);
            if (rootA != rootB) {
                parent[rootB] = rootA;
            }
        };

        for (int gy = 0; gy < gh; gy++) {
            for (int gx = 0; gx < gw; gx++) {
                int idx = gy * gw + gx;
                if (cells[idx].count == 0) continue;

                for (int dy = 0; dy <= 2; dy++) {
                    int minDx = (dy == 0) ? 1 : -2;
                    for (int dx = minDx; dx <= 2; dx++) {
                        int nx = gx + dx;
                        int ny = gy + dy;
                        if (nx >= 0 && nx < gw && ny >= 0 && ny < gh) {
                            int nidx = ny * gw + nx;
                            if (cells[nidx].count > 0) {
                                unionCells(idx, nidx);
                            }
                        }
                    }
                }
            }
        }

        struct ComponentBox {
            int x1 = 999999, y1 = 999999;
            int x2 = -1, y2 = -1;
            int count = 0;
        };
        std::unordered_map<int, ComponentBox> components;
        for (int gy = 0; gy < gh; gy++) {
            for (int gx = 0; gx < gw; gx++) {
                int idx = gy * gw + gx;
                if (cells[idx].count == 0) continue;
                int root = findRoot(findRoot, idx);
                ComponentBox& box = components[root];
                box.count += cells[idx].count;
                box.x1 = std::min(box.x1, cells[idx].minX);
                box.y1 = std::min(box.y1, cells[idx].minY);
                box.x2 = std::max(box.x2, cells[idx].maxX);
                box.y2 = std::max(box.y2, cells[idx].maxY);
            }
        }

        std::vector<ComponentBox> boxes;
        const int PADDING = 6;
        for (auto& kv : components) {
            ComponentBox& b = kv.second;
            if (b.count < 6) continue;

            int bw = b.x2 - b.x1 + 1;
            int bh = b.y2 - b.y1 + 1;
            if (bw > (int)(W * 0.85f) && bh > (int)(H * 0.85f)) {
                SDL_LogWarn(SDL_LOG_CATEGORY_APPLICATION,
                            "[GUI-CALIB] Discarded oversized box (%dx%d) - camera may have been stationary during calibration",
                            bw, bh);
                continue;
            }

            b.x1 = std::max(0, b.x1 - PADDING);
            b.y1 = std::max(0, b.y1 - PADDING);
            b.x2 = std::min(W - 1, b.x2 + PADDING);
            b.y2 = std::min(H - 1, b.y2 + PADDING);
            boxes.push_back(b);
        }

        bool merged = true;
        while (merged) {
            merged = false;
            for (size_t i = 0; i < boxes.size(); i++) {
                for (size_t j = i + 1; j < boxes.size(); j++) {
                    const int MERGE_GAP = 8;
                    if (boxes[i].x1 <= boxes[j].x2 + MERGE_GAP &&
                        boxes[i].x2 + MERGE_GAP >= boxes[j].x1 &&
                        boxes[i].y1 <= boxes[j].y2 + MERGE_GAP &&
                        boxes[i].y2 + MERGE_GAP >= boxes[j].y1) {
                        boxes[i].x1 = std::min(boxes[i].x1, boxes[j].x1);
                        boxes[i].y1 = std::min(boxes[i].y1, boxes[j].y1);
                        boxes[i].x2 = std::max(boxes[i].x2, boxes[j].x2);
                        boxes[i].y2 = std::max(boxes[i].y2, boxes[j].y2);
                        boxes[i].count += boxes[j].count;
                        boxes.erase(boxes.begin() + j);
                        merged = true;
                        break;
                    }
                }
                if (merged) break;
            }
        }

        std::vector<uint8_t> clusteredMask((size_t)W * H, 0);
        for (const auto& b : boxes) {
            int bw = b.x2 - b.x1 + 1;
            for (int y = b.y1; y <= b.y2; y++) {
                memset(&clusteredMask[(size_t)y * W + b.x1], 255, bw);
            }
        }

        [m_CalibMaskTexture replaceRegion:MTLRegionMake2D(0, 0, W, H)
                              mipmapLevel:0
                                withBytes:clusteredMask.data()
                              bytesPerRow:W];

        if (boxes.empty()) {
            SDL_LogWarn(SDL_LOG_CATEGORY_APPLICATION,
                        "[GUI-CALIB] 0 GUI boxes detected (tolerance: %d = %.0f%%). If HUD was not detected, try using a slightly higher tolerance (e.g. 1 or 2).",
                        m_CalibTolerance.load(), (float)m_CalibTolerance.load() * 10.0f);
        } else {
            SDL_LogInfo(SDL_LOG_CATEGORY_APPLICATION,
                        "[GUI-CALIB] Clustered %d GUI bounding boxes (out of %zu components)",
                        (int)boxes.size(), components.size());
            for (size_t i = 0; i < boxes.size(); i++) {
                SDL_LogInfo(SDL_LOG_CATEGORY_APPLICATION,
                            "[GUI-CALIB] Box #%d: [%d, %d] -> [%d, %d] (size %dx%d, %d pixels)",
                            (int)i + 1, boxes[i].x1, boxes[i].y1, boxes[i].x2, boxes[i].y2,
                            boxes[i].x2 - boxes[i].x1 + 1, boxes[i].y2 - boxes[i].y1 + 1, boxes[i].count);
            }
        }
    }

    virtual void renderFrameIntoDrawable(AVFrame* frame, id<CAMetalDrawable> drawable)
    { @autoreleasepool {
        int streamW = frame->width;
        int streamH = frame->height;
        int drawableWidth, drawableHeight;
        SDL_Metal_GetDrawableSize(m_Window, &drawableWidth, &drawableHeight);

        std::array<CVMetalTextureRef, MAX_VIDEO_PLANES> cvMetalTextures;
        size_t planes = getFramePlaneCount(frame);
        SDL_assert(planes <= MAX_VIDEO_PLANES);

        if (frame->format == AV_PIX_FMT_VIDEOTOOLBOX) {
            if (!createTexturesFromFrame(frame, cvMetalTextures)) {
                return;
            }
        }

        setupMetalFX(streamW, streamH, drawableWidth, drawableHeight, m_MetalLayer.pixelFormat);
        ensureCalibrationTextures(streamW, streamH, m_MetalLayer.pixelFormat);

        auto commandBuffer = [m_CommandQueue commandBuffer];

        if (m_PrevFrameTexture != nil && m_CurrFrameTexture != nil) {
            id<MTLBlitCommandEncoder> blit = [commandBuffer blitCommandEncoder];
            [blit copyFromTexture:m_CurrFrameTexture toTexture:m_PrevFrameTexture];
            [blit endEncoding];
        }

        convertYuvToRgbTexture(frame, m_CurrFrameTexture, commandBuffer, cvMetalTextures, planes);

        if (frame->format == AV_PIX_FMT_VIDEOTOOLBOX) {
            [commandBuffer addCompletedHandler:^(id<MTLCommandBuffer>) {
                for (size_t i = 0; i < planes; i++) {
                    CFRelease(cvMetalTextures[i]);
                }
            }];
        }

        CalibState calibState = m_CalibState.load();
        id<MTLTexture> textureToPresent = m_CurrFrameTexture;

        if (calibState == CALIB_RECORDING) {
            if (m_CalibNeedsClear && m_ClearAccumPipelineState != nil && m_CalibMinTexture != nil && m_CalibMaxTexture != nil) {
                id<MTLComputeCommandEncoder> clearEncoder = [commandBuffer computeCommandEncoder];
                [clearEncoder setComputePipelineState:m_ClearAccumPipelineState];
                [clearEncoder setTexture:m_CalibMinTexture atIndex:0];
                [clearEncoder setTexture:m_CalibMaxTexture atIndex:1];
                MTLSize threadgroupSize = MTLSizeMake(16, 16, 1);
                MTLSize threadgroups = MTLSizeMake((m_CalibMinTexture.width + 15) / 16,
                                                   (m_CalibMinTexture.height + 15) / 16, 1);
                [clearEncoder dispatchThreadgroups:threadgroups threadsPerThreadgroup:threadgroupSize];
                [clearEncoder endEncoding];
                m_CalibNeedsClear = false;
            }

            double elapsed = CACurrentMediaTime() - m_CalibStartTime;
            if (elapsed >= 5.0) {
                if (m_FinalizeUIMaskPipelineState != nil && m_CalibMinTexture != nil && m_CalibMaxTexture != nil && m_CalibRawMaskTexture != nil) {
                    int tol = m_CalibTolerance.load();
                    if (tol < 0) tol = 0;
                    if (tol > 9) tol = 9;
                    float toleranceThreshold = 0.16f - (float)tol * (0.14f / 9.0f);

                    id<MTLComputeCommandEncoder> finEncoder = [commandBuffer computeCommandEncoder];
                    [finEncoder setComputePipelineState:m_FinalizeUIMaskPipelineState];
                    [finEncoder setTexture:m_CalibMinTexture atIndex:0];
                    [finEncoder setTexture:m_CalibMaxTexture atIndex:1];
                    [finEncoder setTexture:m_CalibRawMaskTexture atIndex:2];
                    [finEncoder setBytes:&toleranceThreshold length:sizeof(toleranceThreshold) atIndex:0];
                    MTLSize threadgroupSize = MTLSizeMake(16, 16, 1);
                    MTLSize threadgroups = MTLSizeMake((m_CalibRawMaskTexture.width + 15) / 16,
                                                       (m_CalibRawMaskTexture.height + 15) / 16, 1);
                    [finEncoder dispatchThreadgroups:threadgroups threadsPerThreadgroup:threadgroupSize];
                    [finEncoder endEncoding];
                }

                [commandBuffer commit];
                [commandBuffer waitUntilCompleted];

                clusterGuiBoundingBoxes(streamW, streamH);

                m_CalibMaskValid = true;
                m_CalibState.store(CALIB_PREVIEW);
                calibState = CALIB_PREVIEW;
                SDL_LogInfo(SDL_LOG_CATEGORY_APPLICATION,
                            "[GUI-CALIB] 5-second calibration observation complete. Clustered into bounding boxes. Showing 1-second GUI overlay preview...");

                commandBuffer = [m_CommandQueue commandBuffer];
            } else {
                if (m_CalibSampleCount < 5 && elapsed >= (double)m_CalibSampleCount * 1.0) {
                    m_CalibSampleCount++;
                    SDL_LogInfo(SDL_LOG_CATEGORY_APPLICATION,
                                "[GUI-CALIB] Sampling calibration frame %d/5 at t = %.2fs",
                                m_CalibSampleCount, elapsed);

                    if (m_CalibrateUIPipelineState != nil && m_CalibMinTexture != nil && m_CalibMaxTexture != nil && m_CurrFrameTexture != nil) {
                        id<MTLComputeCommandEncoder> calibEncoder = [commandBuffer computeCommandEncoder];
                        [calibEncoder setComputePipelineState:m_CalibrateUIPipelineState];
                        [calibEncoder setTexture:m_CurrFrameTexture atIndex:0];
                        [calibEncoder setTexture:m_CalibMinTexture atIndex:1];
                        [calibEncoder setTexture:m_CalibMaxTexture atIndex:2];
                        MTLSize threadgroupSize = MTLSizeMake(16, 16, 1);
                        MTLSize threadgroups = MTLSizeMake((m_CurrFrameTexture.width + 15) / 16,
                                                           (m_CurrFrameTexture.height + 15) / 16, 1);
                        [calibEncoder dispatchThreadgroups:threadgroups threadsPerThreadgroup:threadgroupSize];
                        [calibEncoder endEncoding];
                    }
                }
            }

            if (m_CalibRecordingIndicatorPipelineState != nil && m_CurrFrameTexture != nil && m_PreviewTexture != nil) {
                id<MTLComputeCommandEncoder> indEncoder = [commandBuffer computeCommandEncoder];
                [indEncoder setComputePipelineState:m_CalibRecordingIndicatorPipelineState];
                [indEncoder setTexture:m_CurrFrameTexture atIndex:0];
                [indEncoder setTexture:m_PreviewTexture atIndex:1];
                int curSample = m_CalibSampleCount;
                [indEncoder setBytes:&curSample length:sizeof(curSample) atIndex:0];
                MTLSize threadgroupSize = MTLSizeMake(16, 16, 1);
                MTLSize threadgroups = MTLSizeMake((m_PreviewTexture.width + 15) / 16,
                                                   (m_PreviewTexture.height + 15) / 16, 1);
                [indEncoder dispatchThreadgroups:threadgroups threadsPerThreadgroup:threadgroupSize];
                [indEncoder endEncoding];
                textureToPresent = m_PreviewTexture;
            }
        }

        if (calibState == CALIB_PREVIEW) {
            double elapsed = CACurrentMediaTime() - m_CalibStartTime;
            if (elapsed >= 6.0) {
                m_CalibState.store(CALIB_IDLE);
                m_HistoryFrameCount = 0;
                m_SubFrameIndex = 0;
                m_FIResetHistory = true;
                SDL_LogInfo(SDL_LOG_CATEGORY_APPLICATION,
                            "[GUI-CALIB] 1-second preview complete. Frame generation resumed with calibrated GUI mask protection!");
                textureToPresent = m_CurrFrameTexture;
            } else {
                if (m_PreviewGUIOverlayPipelineState != nil && m_CalibMaskTexture != nil && m_PreviewTexture != nil) {
                    id<MTLComputeCommandEncoder> prevEncoder = [commandBuffer computeCommandEncoder];
                    [prevEncoder setComputePipelineState:m_PreviewGUIOverlayPipelineState];
                    [prevEncoder setTexture:m_CurrFrameTexture atIndex:0];
                    [prevEncoder setTexture:m_CalibMaskTexture atIndex:1];
                    [prevEncoder setTexture:m_PreviewTexture atIndex:2];
                    MTLSize threadgroupSize = MTLSizeMake(16, 16, 1);
                    MTLSize threadgroups = MTLSizeMake((m_PreviewTexture.width + 15) / 16,
                                                       (m_PreviewTexture.height + 15) / 16, 1);
                    [prevEncoder dispatchThreadgroups:threadgroups threadsPerThreadgroup:threadgroupSize];
                    [prevEncoder endEncoding];
                    textureToPresent = m_PreviewTexture;
                }
            }
        } else if (calibState == CALIB_IDLE) {
            if (StreamingPreferences::get()->frameGenMode == StreamingPreferences::FG_MODE_METALFX &&
                    frame->format == AV_PIX_FMT_VIDEOTOOLBOX) {
                CVPixelBufferRef current = reinterpret_cast<CVPixelBufferRef>(frame->data[3]);
                if (m_MEPrevPixelBuffer != nullptr) {
                    CVPixelBufferRelease(m_MEPrevPixelBuffer);
                }
                m_MEPrevPixelBuffer = copyPixelBufferForHistory(current, streamW, streamH);
            }
        }

        presentRgbTexture(textureToPresent, drawable, commandBuffer);
    }}

    // Caller frees frame after we return
    virtual void renderFrame(AVFrame* frame) override
    { @autoreleasepool {
        // Handle changes to the frame's colorspace from last time we rendered
        if (!updateColorSpaceForFrame(frame)) {
            // Trigger the main thread to recreate the decoder
            SDL_Event event;
            event.type = SDL_RENDER_DEVICE_RESET;
            SDL_PushEvent(&event);
            return;
        }

        // Handle changes to the video size or drawable size
        if (!updateVideoRegionSizeForFrame(frame)) {
            // Trigger the main thread to recreate the decoder
            SDL_Event event;
            event.type = SDL_RENDER_DEVICE_RESET;
            SDL_PushEvent(&event);
            return;
        }

        // Start the display link if necessary
        startDisplayLink();

        {
            static int renderFrameCnt = 0;
            if ((++renderFrameCnt % 60) == 1) {
                SDL_LogInfo(SDL_LOG_CATEGORY_APPLICATION, "[FG-DEBUG] renderFrame() #%d hasDisplayLink=%d", renderFrameCnt, hasDisplayLink());
            }
        }

        if (hasDisplayLink()) {
            // Move the buffers into a new AVFrame
            AVFrame* newFrame = av_frame_alloc();
            av_frame_move_ref(newFrame, frame);

            // Replace any existing unrendered frame with this new one
            // and signal the CAMetalDisplayLink callback
            AVFrame* oldFrame = nullptr;
            SDL_LockMutex(m_FrameLock);
            if (m_LatestUnrenderedFrame != nullptr) {
                oldFrame = m_LatestUnrenderedFrame;
            }
            m_LatestUnrenderedFrame = newFrame;
            SDL_UnlockMutex(m_FrameLock);
            SDL_CondSignal(m_FrameReady);

            av_frame_free(&oldFrame);
        }
        else {
            // Render to the next drawable right now when CAMetalDisplayLink is not in use
            id<CAMetalDrawable> drawable = [m_MetalLayer nextDrawable];
            if (drawable == nullptr) {
                return;
            }

            renderFrameIntoDrawable(frame, drawable);
        }
    }}

    id<MTLDevice> getMetalDevice() {
        if (qgetenv("VT_FORCE_METAL") == "0") {
            SDL_LogInfo(SDL_LOG_CATEGORY_APPLICATION,
                        "Avoiding Metal renderer due to VT_FORCE_METAL=0 override.");
            return nullptr;
        }

        NSArray<id<MTLDevice>> *devices = [MTLCopyAllDevices() autorelease];
        if (devices.count == 0) {
            SDL_LogError(SDL_LOG_CATEGORY_APPLICATION,
                         "No Metal device found!");
            return nullptr;
        }

        // First, try to find a low power (Intel) or unified memory (Apple Silicon) GPU
        for (id<MTLDevice> device in devices) {
            if (device.isLowPower || device.hasUnifiedMemory) {
                return device;
            }
        }

        // Next, we'll just try to pick something internal to the system
        for (id<MTLDevice> device in devices) {
            if (!device.isRemovable) {
                return device;
            }
        }

        // Use the system-default device
        return [MTLCreateSystemDefaultDevice() autorelease];
    }

    virtual bool initialize(PDECODER_PARAMETERS params) override
    { @autoreleasepool {
        int err;

        m_Window = params->window;
        auto prefs = StreamingPreferences::get();
        int streamFps = params->frameRate;
        int targetFps = prefs->fps;
        int displayLinkFps = streamFps;
        m_FrameGenNegotiated = (prefs->frameGenMode != StreamingPreferences::FG_MODE_OFF);
        if (m_FrameGenNegotiated) {
            displayLinkFps = (targetFps > 0) ? targetFps : (streamFps * 2);
        }
        int maxDisplayHz = 60;
        if (@available(macOS 12.0, *)) {
            maxDisplayHz = (int)[NSScreen.mainScreen maximumFramesPerSecond];
            if (maxDisplayHz <= 0) maxDisplayHz = 60;
        }
        if (displayLinkFps > maxDisplayHz) {
            displayLinkFps = maxDisplayHz;
        }
        m_FrameRateRange = CAFrameRateRangeMake(displayLinkFps, displayLinkFps, displayLinkFps);
        m_StreamFps = streamFps;
        m_DisplayFps = displayLinkFps;
        m_SubFrameIndex = 0;
        SDL_LogInfo(SDL_LOG_CATEGORY_APPLICATION,
                    "[FG-DEBUG] initialize(): streamFps=%d targetFps=%d maxDisplayHz=%d -> displayLinkFps=%d (multiplier: %d)",
                    streamFps, targetFps, maxDisplayHz, displayLinkFps,
                    std::max(1, (int)std::round((double)displayLinkFps / (double)streamFps)));

        id<MTLDevice> device = getMetalDevice();
        if (!device) {
            m_InitFailureReason = InitFailureReason::NoSoftwareSupport;
            return false;
        }

        SDL_LogInfo(SDL_LOG_CATEGORY_APPLICATION,
                    "Selected Metal device: %s",
                    device.name.UTF8String);

        if (m_HwAccel && !checkDecoderCapabilities(device, params)) {
            return false;
        }

        err = av_hwdevice_ctx_create(&m_HwContext,
                                     AV_HWDEVICE_TYPE_VIDEOTOOLBOX,
                                     nullptr,
                                     nullptr,
                                     0);
        if (err < 0) {
            SDL_LogWarn(SDL_LOG_CATEGORY_APPLICATION,
                        "av_hwdevice_ctx_create() failed for VT decoder: %d",
                        err);
            m_InitFailureReason = InitFailureReason::NoSoftwareSupport;
            return false;
        }

        // Create the Metal texture cache for our CVPixelBuffers
        NSDictionary *textureAttributes = @{
            // NB: kCVMetalTextureUsage is documented as if it's a key used in the
            // cacheAttributes dictionary, but it is actually for textureAttributes
            // (as confirmed by Metal Validation failures for incorrect usages).
            (__bridge NSString *)kCVMetalTextureUsage: @(MTLTextureUsageShaderRead)
        };

        err = CVMetalTextureCacheCreate(kCFAllocatorDefault,
                                        nullptr,
                                        device,
                                        (__bridge CFDictionaryRef)textureAttributes,
                                        &m_TextureCache);

        if (err != kCVReturnSuccess) {
            SDL_LogError(SDL_LOG_CATEGORY_APPLICATION,
                         "CVMetalTextureCacheCreate() failed: %d",
                         err);
            return false;
        }

        // Compile our shaders
        QString shaderSource = QString::fromUtf8(Path::readDataFile("vt_renderer.metal"));
        m_ShaderLibrary = [device newLibraryWithSource:shaderSource.toNSString() options:nullptr error:nullptr];
        if (!m_ShaderLibrary) {
            SDL_LogError(SDL_LOG_CATEGORY_APPLICATION,
                         "Failed to compile shaders");
            return false;
        }

        // Create a command queue for submission
        m_CommandQueue = [device newCommandQueue];

        m_VTCommandQueue = [device newCommandQueue];

        m_OpticalFlowQueue = dispatch_queue_create("com.moonlight-stream.opticalflow", DISPATCH_QUEUE_SERIAL);

        NSError* compErr = nil;
        id<MTLFunction> blendFunc = [[m_ShaderLibrary newFunctionWithName:@"kernel_temporal_blend"] autorelease];
        if (blendFunc) {
            m_BlendPipelineState = [device newComputePipelineStateWithFunction:blendFunc error:&compErr];
            if (!m_BlendPipelineState) {
                SDL_LogWarn(SDL_LOG_CATEGORY_APPLICATION, "Failed to create blend pipeline state: %s",
                            compErr ? compErr.localizedDescription.UTF8String : "unknown");
            }
        }
        id<MTLFunction> warpFunc = [[m_ShaderLibrary newFunctionWithName:@"kernel_optical_flow_warp"] autorelease];
        if (warpFunc) {
            m_WarpPipelineState = [device newComputePipelineStateWithFunction:warpFunc error:&compErr];
            if (!m_WarpPipelineState) {
                SDL_LogWarn(SDL_LOG_CATEGORY_APPLICATION, "Failed to create warp pipeline state: %s",
                            compErr ? compErr.localizedDescription.UTF8String : "unknown");
            }
        }
        id<MTLFunction> medianMotionFunc = [[m_ShaderLibrary newFunctionWithName:@"kernel_median_motion"] autorelease];
        if (medianMotionFunc) {
            m_MedianMotionPipelineState = [device newComputePipelineStateWithFunction:medianMotionFunc error:&compErr];
            if (!m_MedianMotionPipelineState) {
                SDL_LogWarn(SDL_LOG_CATEGORY_APPLICATION, "Failed to create motion median pipeline state: %s",
                            compErr ? compErr.localizedDescription.UTF8String : "unknown");
            }
        }
        id<MTLFunction> expandMotionFunc = [[m_ShaderLibrary newFunctionWithName:@"kernel_expand_motion"] autorelease];
        if (expandMotionFunc) {
            m_ExpandMotionPipelineState = [device newComputePipelineStateWithFunction:expandMotionFunc error:&compErr];
            if (!m_ExpandMotionPipelineState) {
                SDL_LogWarn(SDL_LOG_CATEGORY_APPLICATION, "Failed to create motion expand pipeline state: %s",
                            compErr ? compErr.localizedDescription.UTF8String : "unknown");
            }
        }
        id<MTLFunction> clearAccumFunc = [[m_ShaderLibrary newFunctionWithName:@"kernel_clear_accum"] autorelease];
        if (clearAccumFunc) {
            m_ClearAccumPipelineState = [device newComputePipelineStateWithFunction:clearAccumFunc error:&compErr];
            if (!m_ClearAccumPipelineState) {
                SDL_LogWarn(SDL_LOG_CATEGORY_APPLICATION, "Failed to create clear accum pipeline state: %s",
                            compErr ? compErr.localizedDescription.UTF8String : "unknown");
            }
        }
        id<MTLFunction> calibUIFunc = [[m_ShaderLibrary newFunctionWithName:@"kernel_calibrate_ui"] autorelease];
        if (calibUIFunc) {
            m_CalibrateUIPipelineState = [device newComputePipelineStateWithFunction:calibUIFunc error:&compErr];
            if (!m_CalibrateUIPipelineState) {
                SDL_LogWarn(SDL_LOG_CATEGORY_APPLICATION, "Failed to create calibrate UI pipeline state: %s",
                            compErr ? compErr.localizedDescription.UTF8String : "unknown");
            }
        }
        id<MTLFunction> finalizeMaskFunc = [[m_ShaderLibrary newFunctionWithName:@"kernel_finalize_ui_mask"] autorelease];
        if (finalizeMaskFunc) {
            m_FinalizeUIMaskPipelineState = [device newComputePipelineStateWithFunction:finalizeMaskFunc error:&compErr];
            if (!m_FinalizeUIMaskPipelineState) {
                SDL_LogWarn(SDL_LOG_CATEGORY_APPLICATION, "Failed to create finalize UI mask pipeline state: %s",
                            compErr ? compErr.localizedDescription.UTF8String : "unknown");
            }
        }
        id<MTLFunction> previewGUIFunc = [[m_ShaderLibrary newFunctionWithName:@"kernel_preview_gui_overlay"] autorelease];
        if (previewGUIFunc) {
            m_PreviewGUIOverlayPipelineState = [device newComputePipelineStateWithFunction:previewGUIFunc error:&compErr];
            if (!m_PreviewGUIOverlayPipelineState) {
                SDL_LogWarn(SDL_LOG_CATEGORY_APPLICATION, "Failed to create preview GUI overlay pipeline state: %s",
                            compErr ? compErr.localizedDescription.UTF8String : "unknown");
            }
        }
        id<MTLFunction> recIndicatorFunc = [[m_ShaderLibrary newFunctionWithName:@"kernel_calib_recording_indicator"] autorelease];
        if (recIndicatorFunc) {
            m_CalibRecordingIndicatorPipelineState = [device newComputePipelineStateWithFunction:recIndicatorFunc error:&compErr];
            if (!m_CalibRecordingIndicatorPipelineState) {
                SDL_LogWarn(SDL_LOG_CATEGORY_APPLICATION, "Failed to create calib recording indicator pipeline state: %s",
                            compErr ? compErr.localizedDescription.UTF8String : "unknown");
            }
        }

        Vertex fullscreenVerts[] =
        {
            { { -1.0f, -1.0f, 0.0f, 1.0f }, { 0.0f, 1.0f } },
            { { -1.0f,  1.0f, 0.0f, 1.0f }, { 0.0f, 0.0f } },
            { {  1.0f, -1.0f, 0.0f, 1.0f }, { 1.0f, 1.0f } },
            { {  1.0f,  1.0f, 0.0f, 1.0f }, { 1.0f, 0.0f } },
        };
        auto bufferOptions = MTLCPUCacheModeWriteCombined | MTLResourceStorageModeManaged;
        m_FullscreenVertexBuffer = [device newBufferWithBytes:fullscreenVerts length:sizeof(fullscreenVerts) options:bufferOptions];

        // Add the Metal view to the window if we're not in test-only mode
        //
        // NB: Test-only renderers may be created on a non-main thread, so
        // we don't want to touch the view hierarchy in that context.
        if (!params->testOnly) {
            m_MetalView = SDL_Metal_CreateView(m_Window);
            if (!m_MetalView) {
                SDL_LogError(SDL_LOG_CATEGORY_APPLICATION,
                             "SDL_Metal_CreateView() failed: %s",
                             SDL_GetError());
                return false;
            }

            m_MetalLayer = (CAMetalLayer*)SDL_Metal_GetLayer(m_MetalView);

            // Choose a device
            m_MetalLayer.device = device;
            m_MetalLayer.framebufferOnly = NO;

            // Allow EDR content if we're streaming in a 10-bit format
            m_MetalLayer.wantsExtendedDynamicRangeContent = !!(params->videoFormat & VIDEO_FORMAT_MASK_10BIT);

            // Allow tearing if V-Sync is off (also requires direct display path)
            m_MetalLayer.displaySyncEnabled = params->enableVsync;
        }

        return true;
    }}

    virtual void notifyOverlayUpdated(Overlay::OverlayType type) override
    { @autoreleasepool {
        SDL_Surface* newSurface = Session::get()->getOverlayManager().getUpdatedOverlaySurface(type);
        bool overlayEnabled = Session::get()->getOverlayManager().isOverlayEnabled(type);
        if (newSurface == nullptr && overlayEnabled) {
            // The overlay is enabled and there is no new surface. Leave the old texture alone.
            return;
        }

        SDL_AtomicLock(&m_OverlayLock);
        auto oldTexture = m_OverlayTextures[type];
        m_OverlayTextures[type] = nullptr;
        SDL_AtomicUnlock(&m_OverlayLock);

        [oldTexture release];

        // If the overlay is disabled, we're done
        if (!overlayEnabled) {
            SDL_FreeSurface(newSurface);
            return;
        }

        // Create a texture to hold our pixel data
        SDL_assert(!SDL_MUSTLOCK(newSurface));
        SDL_assert(newSurface->format->format == SDL_PIXELFORMAT_ARGB8888);
        auto texDesc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                          width:newSurface->w
                                                                         height:newSurface->h
                                                                      mipmapped:NO];
        texDesc.cpuCacheMode = MTLCPUCacheModeWriteCombined;
        texDesc.storageMode = MTLStorageModeManaged;
        texDesc.usage = MTLTextureUsageShaderRead;
        auto newTexture = [m_MetalLayer.device newTextureWithDescriptor:texDesc];

        // Load the pixel data into the new texture
        [newTexture replaceRegion:MTLRegionMake2D(0, 0, newSurface->w, newSurface->h)
                      mipmapLevel:0
                        withBytes:newSurface->pixels
                      bytesPerRow:newSurface->pitch];

        // The surface is no longer required
        SDL_FreeSurface(newSurface);
        newSurface = nullptr;

        SDL_AtomicLock(&m_OverlayLock);
        m_OverlayTextures[type] = newTexture;
        SDL_AtomicUnlock(&m_OverlayLock);
    }}

    virtual bool prepareDecoderContext(AVCodecContext* context, AVDictionary**) override
    {
        if (m_HwAccel) {
            context->hw_device_ctx = av_buffer_ref(m_HwContext);
        }

        SDL_LogInfo(SDL_LOG_CATEGORY_APPLICATION,
                    "Using Metal renderer with %s decoding",
                    m_HwAccel ? "hardware" : "software");

        return true;
    }

    void startDisplayLink()
    {
        if (@available(macOS 14, *)) {
            auto prefs = StreamingPreferences::get();
            bool needsDisplayLink = m_MetalLayer.displaySyncEnabled || (prefs->frameGenMode != StreamingPreferences::FG_MODE_OFF);
            SDL_LogInfo(SDL_LOG_CATEGORY_APPLICATION,
                        "[FG-DEBUG] startDisplayLink() called: threadAlreadyRunning=%d displaySyncEnabled=%d frameGenMode=%d isAppleSilicon=%d needsDisplayLink=%d",
                        m_DisplayLinkThread != nullptr, m_MetalLayer.displaySyncEnabled, (int)prefs->frameGenMode, isAppleSilicon(), needsDisplayLink);
            if (m_DisplayLinkThread != nullptr || !needsDisplayLink || !isAppleSilicon()) {
                return;
            }

            m_DisplayLinkStopping.store(false);
            m_DisplayLinkThread = [[NSThread alloc] initWithBlock:^{
                @autoreleasepool {
                    m_DisplayLinkDelegate = [[DisplayLinkDelegate alloc] initWithRenderer:this];
                    m_MetalDisplayLink = [[CAMetalDisplayLink alloc] initWithMetalLayer:m_MetalLayer];
                    m_MetalDisplayLink.preferredFrameLatency = 1.0f;
                    m_MetalDisplayLink.preferredFrameRateRange = m_FrameRateRange;
                    m_MetalDisplayLink.delegate = m_DisplayLinkDelegate;
                    [m_MetalDisplayLink addToRunLoop:[NSRunLoop currentRunLoop] forMode:NSDefaultRunLoopMode];

                    SDL_LogInfo(SDL_LOG_CATEGORY_APPLICATION,
                                "CAMetalDisplayLink thread started (target: %.0f Hz)",
                                m_FrameRateRange.maximum);

                    while (!m_DisplayLinkStopping.load()) {
                        @autoreleasepool {
                            [[NSRunLoop currentRunLoop] runMode:NSDefaultRunLoopMode
                                                     beforeDate:[NSDate dateWithTimeIntervalSinceNow:0.1]];
                        }
                    }

                    [m_MetalDisplayLink invalidate];
                    [m_MetalDisplayLink release];
                    m_MetalDisplayLink = nil;

                    [m_DisplayLinkDelegate release];
                    m_DisplayLinkDelegate = nil;

                    SDL_LogInfo(SDL_LOG_CATEGORY_APPLICATION, "CAMetalDisplayLink thread stopped");
                }
            }];
            [m_DisplayLinkThread start];
        }
        else {
            SDL_LogWarn(SDL_LOG_CATEGORY_APPLICATION, "[FG-DEBUG] startDisplayLink(): macOS 14 API unavailable at runtime");
        }
    }

    void stopDisplayLink()
    {
        if (@available(macOS 14, *)) {
            if (m_DisplayLinkThread == nullptr) {
                return;
            }

            SDL_LogInfo(SDL_LOG_CATEGORY_APPLICATION, "[FG-DEBUG] stopDisplayLink() called");
            m_DisplayLinkStopping.store(true);
            for (int i = 0; i < 20 && [m_DisplayLinkThread isExecuting]; i++) {
                SDL_Delay(10);
            }
            [m_DisplayLinkThread release];
            m_DisplayLinkThread = nullptr;
        }
    }

    bool hasDisplayLink()
    {
        if (@available(macOS 14, *)) {
            if (m_DisplayLinkThread != nullptr) {
                return true;
            }
        }

        return false;
    }

    int getDecoderColorspace() override
    {
        // macOS seems to handle Rec 601 best
        return COLORSPACE_REC_601;
    }

    int getDecoderCapabilities() override
    {
        return CAPABILITY_REFERENCE_FRAME_INVALIDATION_HEVC |
               CAPABILITY_REFERENCE_FRAME_INVALIDATION_AV1;
    }

    int getRendererAttributes() override
    {
        // Metal supports HDR output
        return RENDERER_ATTRIBUTE_HDR_SUPPORT;
    }

    bool isPixelFormatSupported(int videoFormat, AVPixelFormat pixelFormat) override
    {
        if (m_HwAccel) {
            return pixelFormat == AV_PIX_FMT_VIDEOTOOLBOX;
        }
        else {
            if (pixelFormat == AV_PIX_FMT_VIDEOTOOLBOX) {
                // VideoToolbox frames are always supported
                return true;
            }
            else {
                // Otherwise it's supported if we can map it
                const int expectedPixelDepth = (videoFormat & VIDEO_FORMAT_MASK_10BIT) ? 10 : 8;
                const int expectedLog2ChromaW = (videoFormat & VIDEO_FORMAT_MASK_YUV444) ? 0 : 1;
                const int expectedLog2ChromaH = (videoFormat & VIDEO_FORMAT_MASK_YUV444) ? 0 : 1;

                const AVPixFmtDescriptor* formatDesc = av_pix_fmt_desc_get(pixelFormat);
                if (!formatDesc) {
                    // This shouldn't be possible but handle it anyway
                    SDL_assert(formatDesc);
                    return false;
                }

                int planes = av_pix_fmt_count_planes(pixelFormat);
                return (planes == 2 || planes == 3) &&
                       formatDesc->comp[0].depth == expectedPixelDepth &&
                       formatDesc->log2_chroma_w == expectedLog2ChromaW &&
                       formatDesc->log2_chroma_h == expectedLog2ChromaH;
            }
        }
    }

    bool notifyWindowChanged(PWINDOW_STATE_CHANGE_INFO info) override
    {
        auto unhandledStateFlags = info->stateChangeFlags;

        // We can always handle size changes
        unhandledStateFlags &= ~WINDOW_STATE_CHANGE_SIZE;

        // We can handle monitor changes
        unhandledStateFlags &= ~WINDOW_STATE_CHANGE_DISPLAY;

        // If nothing is left, we handled everything
        return unhandledStateFlags == 0;
    }

    void renderLatestFrameOnDrawable(id<CAMetalDrawable> drawable, CFTimeInterval targetTimestamp)
    {
        AVFrame* frame = nullptr;
        auto prefs = StreamingPreferences::get();

        // Determine how long we can wait depending on how long our CAMetalDisplayLink
        int waitTimeMs = ((targetTimestamp - CACurrentMediaTime()) * 1000) / 2;
        if (waitTimeMs < 0) {
            waitTimeMs = 0;
        }

        int hostFps = (m_StreamFps > 0) ? m_StreamFps : 30;
        int targetFps = (m_DisplayFps > 0) ? m_DisplayFps : 60;
        int multiplier = std::max(1, (int)std::round((double)targetFps / (double)hostFps));

        if (m_SubFrameIndex >= multiplier) {
            m_SubFrameIndex = 0;
        }

        CFTimeInterval now = CACurrentMediaTime();
        if (m_LastFpsTimestamp == 0.0) {
            m_LastFpsTimestamp = now;
        } else if (now - m_LastFpsTimestamp >= 1.0) {
            m_LiveDisplayFps = (double)m_DisplayFramesPresented / (now - m_LastFpsTimestamp);
            m_DisplayFramesPresented = 0;
            m_LastFpsTimestamp = now;
            SDL_LogInfo(SDL_LOG_CATEGORY_APPLICATION,
                        "[FG-DEBUG] Stats - real:%d interp:%d liveFps:%.1f history:%d multiplier:%d (host:%d target:%d)",
                        m_TotalRealFramesPresented, m_TotalInterpFramesPresented, m_LiveDisplayFps, m_HistoryFrameCount, multiplier, hostFps, targetFps);
        }

        CalibState curCalibState = m_CalibState.load();
        if (curCalibState == CALIB_PREVIEW && (CACurrentMediaTime() - m_CalibStartTime >= 6.0)) {
            m_CalibState.store(CALIB_IDLE);
            curCalibState = CALIB_IDLE;
            m_HistoryFrameCount = 0;
            m_SubFrameIndex = 0;
            m_FIResetHistory = true;
            SDL_LogInfo(SDL_LOG_CATEGORY_APPLICATION,
                        "[GUI-CALIB] 1-second preview complete. Resuming frame generation...");
        }

        bool isCalibrating = (curCalibState == CALIB_RECORDING || curCalibState == CALIB_PREVIEW);
        bool frameGenRequested = (prefs->frameGenMode != StreamingPreferences::FG_MODE_OFF);
        bool frameGenRunnable = frameGenRequested && m_FrameGenNegotiated && multiplier > 1 && !isCalibrating;
        if (frameGenRequested && isCalibrating) {
            m_FrameGenState = IFFmpegRenderer::FG_STATE_CALIBRATING;
        }
        else if (frameGenRequested && !frameGenRunnable) {
            m_FrameGenState = IFFmpegRenderer::FG_STATE_NEEDS_RESTART;
        }
        else if (!frameGenRequested) {
            m_FrameGenState = IFFmpegRenderer::FG_STATE_OFF;
        }

        if (!frameGenRunnable) {
            SDL_LockMutex(m_FrameLock);
            if (m_LatestUnrenderedFrame != nullptr || (waitTimeMs > 0 && SDL_CondWaitTimeout(m_FrameReady, m_FrameLock, waitTimeMs) == 0)) {
                frame = m_LatestUnrenderedFrame;
                m_LatestUnrenderedFrame = nullptr;
            }
            SDL_UnlockMutex(m_FrameLock);

            if (frame != nullptr) {
                renderFrameIntoDrawable(frame, drawable);
                m_TotalRealFramesPresented++;
                m_DisplayFramesPresented++;
                av_frame_free(&frame);
            }
            else if (isCalibrating) {
                @autoreleasepool {
                    auto commandBuffer = [m_CommandQueue commandBuffer];
                    id<MTLTexture> texToPresent = ((curCalibState == CALIB_PREVIEW || curCalibState == CALIB_RECORDING) && m_PreviewTexture != nil) ? m_PreviewTexture : m_CurrFrameTexture;
                    if (texToPresent != nil) {
                        presentRgbTexture(texToPresent, drawable, commandBuffer);
                        m_DisplayFramesPresented++;
                    }
                }
            }
            return;
        }

        if (m_HistoryFrameCount >= 2 && m_SubFrameIndex == (multiplier - 1) && multiplier > 1) {
            @autoreleasepool {
                auto commandBuffer = [m_CommandQueue commandBuffer];
                if (prefs->frameGenMode == StreamingPreferences::FG_MODE_VT_LOW_LATENCY) {
                    bool generated = false;
                    if (@available(macOS 26.0, *)) {
                        generated = encodeVTInterpolatedFrame(commandBuffer);
                    }
                    m_FrameGenState = generated ? IFFmpegRenderer::FG_STATE_ACTIVE
                                                : IFFmpegRenderer::FG_STATE_BLEND;
                    if (!generated) {
                        encodeBlend(commandBuffer, 0.5f);
                    }
                    presentRgbTexture(m_InterpFrameTexture, drawable, commandBuffer);
                    if (generated) {
                        m_TotalInterpFramesPresented++;
                    }
                }
                else {
                    presentRgbTexture(m_CurrFrameTexture, drawable, commandBuffer);
                    m_TotalRealFramesPresented++;
                }
                m_DisplayFramesPresented++;
                m_SubFrameIndex = 0;
            }
            return;
        }

        if (m_HistoryFrameCount >= 2 && m_SubFrameIndex > 0 && m_SubFrameIndex < (multiplier - 1)) {
            @autoreleasepool {
                int streamW = m_LastFrameWidth;
                int streamH = m_LastFrameHeight;
                int drawableWidth, drawableHeight;
                SDL_Metal_GetDrawableSize(m_Window, &drawableWidth, &drawableHeight);
                setupMetalFX(streamW, streamH, drawableWidth, drawableHeight, m_MetalLayer.pixelFormat);

                auto commandBuffer = [m_CommandQueue commandBuffer];
                int remainingMs = (int)((targetTimestamp - CACurrentMediaTime()) * 1000.0);
                float alpha = (float)(m_SubFrameIndex + 1) / (float)multiplier;
                encodeInterpolation(commandBuffer, streamW, streamH, nullptr, remainingMs, alpha);

                presentRgbTexture(m_InterpFrameTexture, drawable, commandBuffer);
                m_TotalInterpFramesPresented++;
                m_DisplayFramesPresented++;
                m_SubFrameIndex++;
            }
            return;
        }

        SDL_LockMutex(m_FrameLock);
        if (m_LatestUnrenderedFrame != nullptr || (waitTimeMs > 0 && SDL_CondWaitTimeout(m_FrameReady, m_FrameLock, waitTimeMs) == 0)) {
            frame = m_LatestUnrenderedFrame;
            m_LatestUnrenderedFrame = nullptr;
        }
        SDL_UnlockMutex(m_FrameLock);

        if (frame != nullptr) {
            @autoreleasepool {
                std::array<CVMetalTextureRef, MAX_VIDEO_PLANES> cvMetalTextures;
                size_t planes = getFramePlaneCount(frame);
                SDL_assert(planes <= MAX_VIDEO_PLANES);

                if (frame->format == AV_PIX_FMT_VIDEOTOOLBOX) {
                    if (!createTexturesFromFrame(frame, cvMetalTextures)) {
                        av_frame_free(&frame);
                        return;
                    }
                }

                int streamW = frame->width;
                int streamH = frame->height;
                int drawableWidth, drawableHeight;
                SDL_Metal_GetDrawableSize(m_Window, &drawableWidth, &drawableHeight);

                setupMetalFX(streamW, streamH, drawableWidth, drawableHeight, m_MetalLayer.pixelFormat);

                auto commandBuffer = [m_CommandQueue commandBuffer];

                if (m_HistoryFrameCount >= 1) {
                    id<MTLBlitCommandEncoder> blit = [commandBuffer blitCommandEncoder];
                    [blit copyFromTexture:m_CurrFrameTexture toTexture:m_PrevFrameTexture];
                    [blit endEncoding];
                }

                convertYuvToRgbTexture(frame, m_CurrFrameTexture, commandBuffer, cvMetalTextures, planes);

                if (frame->format == AV_PIX_FMT_VIDEOTOOLBOX) {
                    [commandBuffer addCompletedHandler:^(id<MTLCommandBuffer>) {
                        for (size_t i = 0; i < planes; i++) {
                            CFRelease(cvMetalTextures[i]);
                        }
                    }];
                }

                if (m_HistoryFrameCount < 2) {
                    m_HistoryFrameCount++;
                }

                if (m_HistoryFrameCount < 2 || multiplier <= 1) {
                    refreshMotionReference(frame, streamW, streamH);
                    presentRgbTexture(m_CurrFrameTexture, drawable, commandBuffer);
                    m_TotalRealFramesPresented++;
                    m_DisplayFramesPresented++;
                    m_SubFrameIndex = 0;
                }
                else if (prefs->frameGenMode == StreamingPreferences::FG_MODE_VT_LOW_LATENCY) {
                    if (@available(macOS 26.0, *)) {
                        startVTInterpolation(streamW, streamH, frame, 1.0f / (float)multiplier);
                    }
                    presentRgbTexture(m_PrevFrameTexture, drawable, commandBuffer);
                    m_TotalRealFramesPresented++;
                    m_DisplayFramesPresented++;
                    m_SubFrameIndex = 1;
                }
                else {
                    int remainingMs = (int)((targetTimestamp - CACurrentMediaTime()) * 1000.0);
                    float alpha = 1.0f / (float)multiplier;
                    encodeInterpolation(commandBuffer, streamW, streamH, frame, remainingMs, alpha);

                    presentRgbTexture(m_InterpFrameTexture, drawable, commandBuffer);
                    if (m_FrameGenState == IFFmpegRenderer::FG_STATE_ACTIVE) {
                        m_TotalInterpFramesPresented++;
                    }
                    m_DisplayFramesPresented++;
                    m_SubFrameIndex = 1;
                }

                av_frame_free(&frame);
            }
        }
        else {
            if (m_CurrFrameTexture != nil) {
                @autoreleasepool {
                    auto commandBuffer = [m_CommandQueue commandBuffer];
                    presentRgbTexture(m_CurrFrameTexture, drawable, commandBuffer);
                    m_DisplayFramesPresented++;
                }
            }
        }
    }

    bool getMetalFxStats(int* inW, int* inH, int* outW, int* outH, int* fgMode, uint32_t* interpFrames, double* displayFps, int* upscaleEngine = nullptr, int* fgState = nullptr) override
    {
        auto prefs = StreamingPreferences::get();
        if (fgMode) *fgMode = prefs->frameGenMode;
        if (fgState) *fgState = m_FrameGenState;
        if (interpFrames) *interpFrames = (uint32_t)m_TotalInterpFramesPresented;
        if (displayFps) *displayFps = m_LiveDisplayFps;

        if (inW) *inW = m_LastScalerInWidth;
        if (inH) *inH = m_LastScalerInHeight;
        if (outW) *outW = m_LastScalerOutWidth;
        if (outH) *outH = m_LastScalerOutHeight;
        if (upscaleEngine) *upscaleEngine = (prefs->enableMetalFx && m_SpatialScaler != nil) ? 1 : 0;
        return true;
    }

private:
    bool m_HwAccel;
    SDL_Window* m_Window;
    AVBufferRef* m_HwContext;
    CAMetalLayer* m_MetalLayer;
    CAMetalDisplayLink* m_MetalDisplayLink API_AVAILABLE(macos(14.0));
    NSThread* m_DisplayLinkThread;
    DisplayLinkDelegate* m_DisplayLinkDelegate;
    std::atomic<bool> m_DisplayLinkStopping;
    CAFrameRateRange m_FrameRateRange;
    AVFrame* m_LatestUnrenderedFrame;
    SDL_mutex* m_FrameLock;
    SDL_cond* m_FrameReady;
    CVMetalTextureCacheRef m_TextureCache;
    id<MTLBuffer> m_CscParamsBuffer;
    id<MTLBuffer> m_VideoVertexBuffer;
    id<MTLTexture> m_OverlayTextures[Overlay::OverlayMax];
    SDL_SpinLock m_OverlayLock;
    id<MTLRenderPipelineState> m_VideoPipelineState;
    id<MTLRenderPipelineState> m_BiplanarVideoPipelineState;
    id<MTLRenderPipelineState> m_Chroma420SimPipelineState;
    id<MTLBuffer> m_VtCscParamsBuffer;
    id<MTLRenderPipelineState> m_OverlayPipelineState;
    id<MTLLibrary> m_ShaderLibrary;
    id<MTLCommandQueue> m_CommandQueue;
    id<MTLCommandQueue> m_VTCommandQueue;
    id<MTLTexture> m_SwMappingTextures[MAX_VIDEO_PLANES];
    SDL_MetalView m_MetalView;
    int m_LastFrameWidth;
    int m_LastFrameHeight;
    int m_LastDrawableWidth;
    int m_LastDrawableHeight;

    id<MTLFXSpatialScaler> m_SpatialScaler;
    id<MTLTexture> m_VTSmallRgbTexture;
    id<MTLFXSpatialScaler> m_VTUpscaler;
    int m_VTUpscalerInWidth;
    int m_VTUpscalerInHeight;
    int m_VTUpscalerOutWidth;
    int m_VTUpscalerOutHeight;
    id<MTLTexture> m_IntermediateRgbTexture;
    id<MTLTexture> m_PrevFrameTexture;
    id<MTLTexture> m_CurrFrameTexture;
    id<MTLTexture> m_InterpFrameTexture;
    id<MTLTexture> m_VTInterpFrameTextureA;
    id<MTLTexture> m_VTInterpFrameTextureB;
    id<MTLTexture> m_VTInterpFrameTextureFront;
    id<MTLTexture> m_FlowTexture;
    CVMetalTextureRef m_FlowTextureRef;
    CVMetalTextureRef m_PrevFlowTextureRef;
    SDL_mutex* m_FlowTextureLock;
    dispatch_queue_t m_OpticalFlowQueue;
    std::atomic<bool> m_FlowComputeInFlight;
    id<MTLBuffer> m_FullscreenVertexBuffer;
    id<MTLComputePipelineState> m_BlendPipelineState;
    id<MTLComputePipelineState> m_WarpPipelineState;
    CVPixelBufferRef m_PrevPixelBuffer;
    CVPixelBufferRef m_CurrPixelBuffer;
    CMTime m_PrevPixelBufferPTS;
    CMTime m_CurrPixelBufferPTS;
    VTPixelTransferSessionRef m_VTPixelTransferSession;
    CVPixelBufferPoolRef m_VTHistoryPixelBufferPool;
    OSType m_VTHistoryPixelBufferFormat;
    int m_VTHistoryPixelBufferWidth;
    int m_VTHistoryPixelBufferHeight;
    bool m_VTHistoryPixelBufferUsesConfigAttrs;

    VTFrameProcessor* m_VTFrameProcessor API_AVAILABLE(macos(26.0));
    VTLowLatencyFrameInterpolationConfiguration* m_VTFrameInterpolationConfig API_AVAILABLE(macos(26.0));
    CVPixelBufferPoolRef m_VTInterpolationOutputPool;
    SDL_mutex* m_VTInterpolationLock;
    int m_VTInterpolationWidth;
    int m_VTInterpolationHeight;
    std::atomic<bool> m_VTSessionSetupInFlight;
    bool m_VTInterpFrameValid;
    uint64_t m_VTFrameCounter;
    uint64_t m_VTPendingFrameIndex;
    uint64_t m_VTCompletedFrameIndex;
    std::atomic<bool> m_VTComputeInFlight;
    int m_VTConsecutiveFailures;
    int m_LastScalerInWidth;
    int m_LastScalerInHeight;
    int m_LastScalerOutWidth;
    int m_LastScalerOutHeight;
    MTLPixelFormat m_LastScalerFormat;
    id<MTLRenderPipelineState> m_RgbBlitPipelineState;
    int m_HistoryFrameCount;
    int m_SubFrameIndex;
    int m_StreamFps;
    int m_DisplayFps;
    int m_TotalRealFramesPresented;
    int m_TotalInterpFramesPresented;
    int m_DisplayFramesPresented;
    CFTimeInterval m_LastFpsTimestamp;
    double m_LiveDisplayFps;

    id<MTLFXFrameInterpolator> m_FrameInterpolator API_AVAILABLE(macos(26.0));
    VTMotionEstimationSessionRef m_MotionEstimationSession API_AVAILABLE(macos(26.0));
    id<MTLComputePipelineState> m_ExpandMotionPipelineState;
    id<MTLComputePipelineState> m_MedianMotionPipelineState;
    id<MTLTexture> m_FIBlockMotionTexture;
    id<MTLTexture> m_FIMotionTexture;
    id<MTLTexture> m_FIDepthTexture;
    id<MTLTexture> m_FIUITexture;

    enum CalibState {
        CALIB_IDLE = 0,
        CALIB_RECORDING,
        CALIB_PREVIEW
    };
    std::atomic<CalibState> m_CalibState;
    std::atomic<int> m_CalibTolerance;
    double m_CalibStartTime;
    int m_CalibSampleCount;
    bool m_CalibMaskValid;
    bool m_CalibNeedsClear;

    id<MTLTexture> m_CalibMinTexture;
    id<MTLTexture> m_CalibMaxTexture;
    id<MTLTexture> m_CalibRawMaskTexture;
    id<MTLTexture> m_CalibMaskTexture;
    id<MTLTexture> m_EmptyMaskTexture;
    id<MTLTexture> m_PreviewTexture;

    id<MTLComputePipelineState> m_ClearAccumPipelineState;
    id<MTLComputePipelineState> m_CalibrateUIPipelineState;
    id<MTLComputePipelineState> m_FinalizeUIMaskPipelineState;
    id<MTLComputePipelineState> m_PreviewGUIOverlayPipelineState;
    id<MTLComputePipelineState> m_CalibRecordingIndicatorPipelineState;
    int m_FIWidth;
    int m_FIHeight;
    int m_MEWidth;
    int m_MEHeight;
    bool m_FISetupFailed;
    bool m_MESetupFailed;
    bool m_FIResetHistory;
    bool m_FrameGenNegotiated;
    int m_FIWarmupFrames;
    bool m_FIMotionValid;
    int m_FrameGenState;
    CVPixelBufferRef m_MEPrevPixelBuffer;
};

@implementation DisplayLinkDelegate {
    VTMetalRenderer* _renderer;
}

- (id)initWithRenderer:(VTMetalRenderer *)renderer {
    _renderer = renderer;
    return self;
}

- (void)metalDisplayLink:(CAMetalDisplayLink *)link
             needsUpdate:(CAMetalDisplayLinkUpdate *)update API_AVAILABLE(macos(14.0)) {
    static int dlCallbackCnt = 0;
    if ((++dlCallbackCnt % 60) == 1) {
        SDL_LogInfo(SDL_LOG_CATEGORY_APPLICATION, "[FG-DEBUG] DisplayLink callback #%d", dlCallbackCnt);
    }
    _renderer->renderLatestFrameOnDrawable(update.drawable, update.targetTimestamp);
}

@end

IFFmpegRenderer* VTMetalRendererFactory::createRenderer(bool hwAccel) {
    return new VTMetalRenderer(hwAccel);
}

void triggerMetalGuiCalibration(int tolerance) {
    if (s_ActiveMetalRenderer != nullptr) {
        s_ActiveMetalRenderer->startGuiCalibration(tolerance);
    }
}

