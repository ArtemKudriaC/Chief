#import <Foundation/Foundation.h>
#import <CoreGraphics/CoreGraphics.h>
#import <CoreMedia/CoreMedia.h>
#import <CoreVideo/CoreVideo.h>
#import <ScreenCaptureKit/ScreenCaptureKit.h>
#import <dispatch/dispatch.h>
#import <stdlib.h>
#import <string.h>

typedef void (*ChiefScFrameCallback)(
    void *ctx,
    const uint8_t *bgra_base,
    uint32_t width,
    uint32_t height,
    uint32_t bytes_per_row,
    uint32_t display_id,
    double backing_scale
);

static char *chief_sc_strdup_ns(NSString *str) {
    if (!str) {
        return NULL;
    }
    const char *utf8 = [str UTF8String];
    return utf8 ? strdup(utf8) : NULL;
}

static double chief_sc_display_scale(uint32_t display_id) {
    CGDisplayModeRef mode = CGDisplayCopyDisplayMode((CGDirectDisplayID)display_id);
    if (!mode) {
        return 1.0;
    }
    double px_w = (double)CGDisplayModeGetPixelWidth(mode);
    double pt_w = (double)CGDisplayModeGetWidth(mode);
    CGDisplayModeRelease(mode);
    if (px_w > 0.0 && pt_w > 0.0) {
        double scale = px_w / pt_w;
        if (scale < 1.0) return 1.0;
        if (scale > 4.0) return 4.0;
        return scale;
    }
    return 1.0;
}

API_AVAILABLE(macos(12.3))
@interface ChiefSCStreamSession : NSObject <SCStreamOutput, SCStreamDelegate>
@property (nonatomic, strong) SCStream *stream;
@property (nonatomic, strong) dispatch_queue_t sampleQueue;
@property (nonatomic, assign) ChiefScFrameCallback callback;
@property (nonatomic, assign) void *callbackCtx;
@property (nonatomic, assign) uint32_t displayId;
@property (nonatomic, assign) double backingScale;
@property (atomic, assign) BOOL stopped;
@end

@implementation ChiefSCStreamSession

- (void)stream:(SCStream *)stream
    didOutputSampleBuffer:(CMSampleBufferRef)sampleBuffer
                   ofType:(SCStreamOutputType)type {
    (void)stream;
    if (self.stopped || type != SCStreamOutputTypeScreen || !sampleBuffer || !self.callback) {
        return;
    }
    if (!CMSampleBufferIsValid(sampleBuffer) || !CMSampleBufferDataIsReady(sampleBuffer)) {
        return;
    }

    // Skip idle/blank/suspended frames so static desktops incur near-zero overhead.
    CFArrayRef attachments = CMSampleBufferGetSampleAttachmentsArray(sampleBuffer, false);
    if (attachments && CFArrayGetCount(attachments) > 0) {
        CFDictionaryRef first = (CFDictionaryRef)CFArrayGetValueAtIndex(attachments, 0);
        if (first) {
            CFTypeRef statusVal = CFDictionaryGetValue(first, (__bridge const void *)SCStreamFrameInfoStatus);
            if (statusVal && CFGetTypeID(statusVal) == CFNumberGetTypeID()) {
                NSInteger statusRaw = 0;
                if (CFNumberGetValue((CFNumberRef)statusVal, kCFNumberNSIntegerType, &statusRaw)) {
                    SCFrameStatus status = (SCFrameStatus)statusRaw;
                    if (status != SCFrameStatusComplete && status != SCFrameStatusStarted) {
                        return;
                    }
                }
            }
        }
    }

    CVImageBufferRef imageBuffer = CMSampleBufferGetImageBuffer(sampleBuffer);
    if (!imageBuffer) {
        return;
    }

    if (CVPixelBufferLockBaseAddress(imageBuffer, kCVPixelBufferLock_ReadOnly) != kCVReturnSuccess) {
        return;
    }

    const uint8_t *base = (const uint8_t *)CVPixelBufferGetBaseAddress(imageBuffer);
    size_t width = CVPixelBufferGetWidth(imageBuffer);
    size_t height = CVPixelBufferGetHeight(imageBuffer);
    size_t bytesPerRow = CVPixelBufferGetBytesPerRow(imageBuffer);

    if (base && width > 0 && height > 0 && bytesPerRow >= width * 4) {
        self.callback(
            self.callbackCtx,
            base,
            (uint32_t)width,
            (uint32_t)height,
            (uint32_t)bytesPerRow,
            self.displayId,
            self.backingScale
        );
    }

    CVPixelBufferUnlockBaseAddress(imageBuffer, kCVPixelBufferLock_ReadOnly);
}

- (void)stream:(SCStream *)stream didStopWithError:(NSError *)error {
    (void)stream;
    (void)error;
    self.stopped = YES;
}

@end

/// Starts a ScreenCaptureKit stream on `display_id` strictly excluding all windows owned by
/// `exclude_pid` (Chief's own PID so HUD & overlay never appear in captured frames).
void *chief_sc_start(
    uint32_t display_id,
    int32_t exclude_pid,
    double fps,
    ChiefScFrameCallback callback,
    void *callback_ctx,
    char **out_error
) {
    if (out_error) {
        *out_error = NULL;
    }
    if (!callback) {
        if (out_error) {
            *out_error = strdup("ScreenCaptureKit callback is null");
        }
        return NULL;
    }

    if (@available(macOS 12.3, *)) {
        @autoreleasepool {
            __block SCShareableContent *content = nil;
            __block NSError *contentErr = nil;
            dispatch_semaphore_t sem = dispatch_semaphore_create(0);

            [SCShareableContent getShareableContentExcludingDesktopWindows:NO
                                                       onScreenWindowsOnly:YES
                                                         completionHandler:^(SCShareableContent *sc, NSError *err) {
                content = sc;
                contentErr = err;
                dispatch_semaphore_signal(sem);
            }];

            dispatch_time_t timeout = dispatch_time(DISPATCH_TIME_NOW, (int64_t)(3.0 * NSEC_PER_SEC));
            if (dispatch_semaphore_wait(sem, timeout) != 0) {
                if (out_error) {
                    *out_error = strdup("Timed out querying ScreenCaptureKit shareable content");
                }
                return NULL;
            }
            if (!content || content.displays.count == 0) {
                if (out_error) {
                    NSString *msg = contentErr ? contentErr.localizedDescription : @"No shareable displays available";
                    *out_error = chief_sc_strdup_ns(msg);
                }
                return NULL;
            }

            SCDisplay *targetDisplay = nil;
            for (SCDisplay *disp in content.displays) {
                if ((uint32_t)disp.displayID == display_id) {
                    targetDisplay = disp;
                    break;
                }
            }
            if (!targetDisplay) {
                targetDisplay = content.displays.firstObject;
            }

            // Strictly exclude all windows belonging to Chief's own PID (HUD + click-through overlay).
            NSMutableArray<SCRunningApplication *> *excludedApps = [NSMutableArray array];
            if (exclude_pid > 0) {
                for (SCRunningApplication *app in content.applications) {
                    if ((int32_t)app.processID == exclude_pid) {
                        [excludedApps addObject:app];
                    }
                }
            }

            SCContentFilter *filter = [[SCContentFilter alloc] initWithDisplay:targetDisplay
                                                          excludingApplications:excludedApps
                                                               exceptingWindows:@[]];

            uint32_t resolvedId = (uint32_t)targetDisplay.displayID;
            double scale = chief_sc_display_scale(resolvedId);
            size_t pixelW = (size_t)llround((double)targetDisplay.width * scale);
            size_t pixelH = (size_t)llround((double)targetDisplay.height * scale);
            // Cap backing resolution at 4K while preserving aspect ratio for crisp Retina OCR.
            if (pixelW > 3840 || pixelH > 2160) {
                double ratio = fmin(3840.0 / (double)pixelW, 2160.0 / (double)pixelH);
                pixelW = (size_t)llround((double)pixelW * ratio);
                pixelH = (size_t)llround((double)pixelH * ratio);
            }
            if (pixelW < 64) pixelW = 64;
            if (pixelH < 64) pixelH = 64;

            double clampedFps = fps;
            if (clampedFps < 1.0) clampedFps = 1.0;
            if (clampedFps > 10.0) clampedFps = 10.0;

            SCStreamConfiguration *cfg = [[SCStreamConfiguration alloc] init];
            cfg.width = pixelW;
            cfg.height = pixelH;
            cfg.pixelFormat = kCVPixelFormatType_32BGRA;
            cfg.minimumFrameInterval = CMTimeMakeWithSeconds(1.0 / clampedFps, 600);
            cfg.queueDepth = 3;
            cfg.showsCursor = NO;
            if (@available(macOS 13.0, *)) {
                cfg.capturesAudio = NO;
            }

            ChiefSCStreamSession *session = [[ChiefSCStreamSession alloc] init];
            session.callback = callback;
            session.callbackCtx = callback_ctx;
            session.displayId = resolvedId;
            session.backingScale = scale;
            session.stopped = NO;

            dispatch_queue_attr_t attr = dispatch_queue_attr_make_with_qos_class(
                DISPATCH_QUEUE_SERIAL,
                QOS_CLASS_UTILITY,
                0
            );
            session.sampleQueue = dispatch_queue_create("dev.chief.live_capture", attr);

            SCStream *stream = [[SCStream alloc] initWithFilter:filter
                                                  configuration:cfg
                                                       delegate:session];
            session.stream = stream;

            NSError *addErr = nil;
            BOOL added = [stream addStreamOutput:session
                                            type:SCStreamOutputTypeScreen
                              sampleHandlerQueue:session.sampleQueue
                                           error:&addErr];
            if (!added) {
                if (out_error) {
                    NSString *msg = addErr ? addErr.localizedDescription : @"Failed to add SCStream output";
                    *out_error = chief_sc_strdup_ns(msg);
                }
                return NULL;
            }

            __block NSError *startErr = nil;
            dispatch_semaphore_t startSem = dispatch_semaphore_create(0);
            [stream startCaptureWithCompletionHandler:^(NSError *err) {
                startErr = err;
                dispatch_semaphore_signal(startSem);
            }];

            dispatch_time_t startTimeout = dispatch_time(DISPATCH_TIME_NOW, (int64_t)(3.0 * NSEC_PER_SEC));
            if (dispatch_semaphore_wait(startSem, startTimeout) != 0) {
                session.stopped = YES;
                if (out_error) {
                    *out_error = strdup("Timed out starting ScreenCaptureKit stream");
                }
                return NULL;
            }
            if (startErr) {
                session.stopped = YES;
                if (out_error) {
                    *out_error = chief_sc_strdup_ns(startErr.localizedDescription);
                }
                return NULL;
            }

            return (void *)CFBridgingRetain(session);
        }
    } else {
        if (out_error) {
            *out_error = strdup("ScreenCaptureKit requires macOS 12.3 or newer");
        }
        return NULL;
    }
}

void chief_sc_stop(void *handle) {
    if (!handle) {
        return;
    }
    if (@available(macOS 12.3, *)) {
        @autoreleasepool {
            ChiefSCStreamSession *session = (ChiefSCStreamSession *)CFBridgingRelease(handle);
            session.stopped = YES;
            session.callback = NULL;
            if (session.stream) {
                dispatch_semaphore_t sem = dispatch_semaphore_create(0);
                [session.stream stopCaptureWithCompletionHandler:^(NSError *err) {
                    (void)err;
                    dispatch_semaphore_signal(sem);
                }];
                dispatch_time_t timeout = dispatch_time(DISPATCH_TIME_NOW, (int64_t)(1.5 * NSEC_PER_SEC));
                dispatch_semaphore_wait(sem, timeout);
            }
            session.stream = nil;
        }
    }
}

void chief_sc_free_error(char *err) {
    if (err) {
        free(err);
    }
}
