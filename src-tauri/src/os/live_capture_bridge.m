#import <Foundation/Foundation.h>
#import <CoreGraphics/CoreGraphics.h>
#import <CoreMedia/CoreMedia.h>
#import <CoreVideo/CoreVideo.h>
#import <ScreenCaptureKit/ScreenCaptureKit.h>
#import <dispatch/dispatch.h>
#import <math.h>
#import <stdlib.h>
#import <string.h>

typedef void (*ChiefScPaneFrameCallback)(
    void *ctx,
    const uint8_t *bgra_base,
    uint32_t width,
    uint32_t height,
    uint32_t bytes_per_row,
    double age_ms
);

typedef struct {
    uint8_t *bgra;
    size_t len;
    uint32_t width;
    uint32_t height;
    uint32_t display_id;
    double backing_scale;
} ChiefScSnapshot;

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

/// Captures a single native-resolution display frame via `SCScreenshotManager` (macOS 14+),
/// strictly excluding all windows owned by `exclude_pid` (Chief's own HUD & overlay).
/// Runs in ~15–25ms directly into an in-memory 32-bit BGRA buffer with zero disk writes
/// and no persistent `SCStream` session or menu-bar capture indicator.
int chief_sc_capture_once(
    uint32_t display_id,
    int32_t exclude_pid,
    ChiefScSnapshot *out_snapshot,
    char **out_error
) {
    if (out_error) {
        *out_error = NULL;
    }
    if (!out_snapshot) {
        if (out_error) {
            *out_error = strdup("Null output snapshot pointer");
        }
        return -1;
    }
    memset(out_snapshot, 0, sizeof(ChiefScSnapshot));

    if (@available(macOS 14.0, *)) {
        @autoreleasepool {
            __block SCShareableContent *content = nil;
            __block NSError *contentErr = nil;
            dispatch_semaphore_t contentSem = dispatch_semaphore_create(0);

            [SCShareableContent getShareableContentExcludingDesktopWindows:NO
                                                       onScreenWindowsOnly:YES
                                                         completionHandler:^(SCShareableContent *sc, NSError *err) {
                content = sc;
                contentErr = err;
                dispatch_semaphore_signal(contentSem);
            }];

            dispatch_time_t timeout = dispatch_time(DISPATCH_TIME_NOW, (int64_t)(2.5 * NSEC_PER_SEC));
            if (dispatch_semaphore_wait(contentSem, timeout) != 0) {
                if (out_error) {
                    *out_error = strdup("Timed out querying ScreenCaptureKit shareable content");
                }
                return -1;
            }
            if (!content || content.displays.count == 0) {
                if (out_error) {
                    NSString *msg = contentErr ? contentErr.localizedDescription : @"No shareable displays available";
                    *out_error = chief_sc_strdup_ns(msg);
                }
                return -1;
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
            if (pixelW > 3840 || pixelH > 2160) {
                double ratio = fmin(3840.0 / (double)pixelW, 2160.0 / (double)pixelH);
                pixelW = (size_t)llround((double)pixelW * ratio);
                pixelH = (size_t)llround((double)pixelH * ratio);
            }
            if (pixelW < 64) pixelW = 64;
            if (pixelH < 64) pixelH = 64;

            SCStreamConfiguration *cfg = [[SCStreamConfiguration alloc] init];
            cfg.width = pixelW;
            cfg.height = pixelH;
            cfg.pixelFormat = kCVPixelFormatType_32BGRA;
            cfg.showsCursor = NO;
            cfg.capturesAudio = NO;

            __block CGImageRef capturedImage = NULL;
            __block NSError *captureErr = nil;
            dispatch_semaphore_t capSem = dispatch_semaphore_create(0);

            [SCScreenshotManager captureImageWithFilter:filter
                                          configuration:cfg
                                      completionHandler:^(CGImageRef sampleImage, NSError *err) {
                if (sampleImage) {
                    capturedImage = CGImageRetain(sampleImage);
                }
                captureErr = err;
                dispatch_semaphore_signal(capSem);
            }];

            dispatch_time_t capTimeout = dispatch_time(DISPATCH_TIME_NOW, (int64_t)(2.5 * NSEC_PER_SEC));
            if (dispatch_semaphore_wait(capSem, capTimeout) != 0) {
                if (out_error) {
                    *out_error = strdup("Timed out waiting for SCScreenshotManager one-shot capture");
                }
                return -1;
            }
            if (!capturedImage) {
                if (out_error) {
                    NSString *msg = captureErr ? captureErr.localizedDescription : @"SCScreenshotManager returned no image";
                    *out_error = chief_sc_strdup_ns(msg);
                }
                return -1;
            }

            size_t w = CGImageGetWidth(capturedImage);
            size_t h = CGImageGetHeight(capturedImage);
            if (w == 0 || h == 0) {
                CGImageRelease(capturedImage);
                if (out_error) {
                    *out_error = strdup("Captured image has zero dimensions");
                }
                return -1;
            }

            size_t rowBytes = w * 4;
            size_t totalBytes = rowBytes * h;
            uint8_t *buf = (uint8_t *)malloc(totalBytes);
            if (!buf) {
                CGImageRelease(capturedImage);
                if (out_error) {
                    *out_error = strdup("Out of memory allocating BGRA snapshot buffer");
                }
                return -1;
            }

            CGColorSpaceRef cs = CGColorSpaceCreateDeviceRGB();
            if (!cs) {
                free(buf);
                CGImageRelease(capturedImage);
                if (out_error) {
                    *out_error = strdup("Could not create RGB color space");
                }
                return -1;
            }

            CGContextRef ctx = CGBitmapContextCreate(
                buf,
                w,
                h,
                8,
                rowBytes,
                cs,
                kCGBitmapByteOrder32Little | kCGImageAlphaPremultipliedFirst
            );
            CGColorSpaceRelease(cs);
            if (!ctx) {
                free(buf);
                CGImageRelease(capturedImage);
                if (out_error) {
                    *out_error = strdup("Could not create BGRA bitmap context");
                }
                return -1;
            }

            CGContextSetBlendMode(ctx, kCGBlendModeCopy);
            CGContextDrawImage(ctx, CGRectMake(0, 0, (CGFloat)w, (CGFloat)h), capturedImage);
            CGContextRelease(ctx);
            CGImageRelease(capturedImage);

            out_snapshot->bgra = buf;
            out_snapshot->len = totalBytes;
            out_snapshot->width = (uint32_t)w;
            out_snapshot->height = (uint32_t)h;
            out_snapshot->display_id = resolvedId;
            out_snapshot->backing_scale = scale;
            return 0;
        }
    } else {
        if (out_error) {
            *out_error = strdup("One-shot SCScreenshotManager requires macOS 14.0 or newer");
        }
        return -1;
    }
}

void chief_sc_snapshot_free(ChiefScSnapshot snapshot) {
    if (snapshot.bgra) {
        free(snapshot.bgra);
    }
}

void chief_sc_free_error(char *err) {
    if (err) {
        free(err);
    }
}

API_AVAILABLE(macos(12.3))
@interface ChiefScanPaneStreamSession : NSObject <SCStreamOutput, SCStreamDelegate>
@property (nonatomic, strong) SCStream *stream;
@property (nonatomic, strong) dispatch_queue_t sampleQueue;
@property (nonatomic, assign) ChiefScPaneFrameCallback callback;
@property (nonatomic, assign) void *callbackCtx;
@property (atomic, assign) BOOL stopped;
@end

@implementation ChiefScanPaneStreamSession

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
    // Presentation time is on the host clock: how long ago the compositor produced this frame.
    double ageMs = CMTimeGetSeconds(CMTimeSubtract(
        CMClockGetTime(CMClockGetHostTimeClock()),
        CMSampleBufferGetPresentationTimeStamp(sampleBuffer))) * 1000.0;
    if (base && width > 0 && height > 0 && bytesPerRow >= width * 4) {
        self.callback(
            self.callbackCtx,
            base,
            (uint32_t)width,
            (uint32_t)height,
            (uint32_t)bytesPerRow,
            ageMs
        );
    }

    CVPixelBufferUnlockBaseAddress(imageBuffer, kCVPixelBufferLock_ReadOnly);
}

- (void)stream:(SCStream *)stream didStopWithError:(NSError *)error {
    (void)stream;
    self.stopped = YES;
    NSLog(@"Chief capture stream ended: %@", error.localizedDescription);
    // A call without pixels tells Rust the stream is over. On the sample queue, where stopping
    // clears the callback, so the context is still alive whenever this runs.
    dispatch_async(self.sampleQueue, ^{
        if (self.callback) {
            self.callback(self.callbackCtx, NULL, 0, 0, 0, 0.0);
        }
    });
}

@end

/// Opens a task-scoped temporary `SCStream` cropped via `sourceRect` strictly to the target
/// scrollable pane (display-local logical points), excluding Chief's own PID. Must be closed
/// via `chief_sc_stop_pane_stream` immediately when `scan_scroll_ocr` ends.
void *chief_sc_start_pane_stream(
    uint32_t display_id,
    int32_t exclude_pid,
    double src_x,
    double src_y,
    double src_w,
    double src_h,
    double fps,
    uint32_t max_edge_px,
    ChiefScPaneFrameCallback callback,
    void *callback_ctx,
    char **out_error
) {
    if (out_error) {
        *out_error = NULL;
    }
    if (!callback || src_w < 20.0 || src_h < 20.0) {
        if (out_error) {
            *out_error = strdup("Invalid pane stream parameters");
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

            dispatch_time_t timeout = dispatch_time(DISPATCH_TIME_NOW, (int64_t)(2.5 * NSEC_PER_SEC));
            if (dispatch_semaphore_wait(sem, timeout) != 0) {
                if (out_error) {
                    *out_error = strdup("Timed out querying ScreenCaptureKit content for pane stream");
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
            double dispW = (double)targetDisplay.width;
            double dispH = (double)targetDisplay.height;
            double rx = fmax(0.0, fmin(src_x, dispW - 20.0));
            double ry = fmax(0.0, fmin(src_y, dispH - 20.0));
            double rw = fmax(20.0, fmin(src_w, dispW - rx));
            double rh = fmax(20.0, fmin(src_h, dispH - ry));

            size_t pixelW = (size_t)llround(rw * scale);
            size_t pixelH = (size_t)llround(rh * scale);
            double maxEdge = (double)max_edge_px;
            if ((double)pixelW > maxEdge || (double)pixelH > maxEdge) {
                double ratio = fmin(maxEdge / (double)pixelW, maxEdge / (double)pixelH);
                pixelW = (size_t)llround((double)pixelW * ratio);
                pixelH = (size_t)llround((double)pixelH * ratio);
            }
            if (pixelW < 64) pixelW = 64;
            if (pixelH < 64) pixelH = 64;

            double clampedFps = fmax(10.0, fmin(fps, 60.0));
            SCStreamConfiguration *cfg = [[SCStreamConfiguration alloc] init];
            cfg.sourceRect = CGRectMake((CGFloat)rx, (CGFloat)ry, (CGFloat)rw, (CGFloat)rh);
            cfg.width = pixelW;
            cfg.height = pixelH;
            cfg.pixelFormat = kCVPixelFormatType_32BGRA;
            cfg.minimumFrameInterval = CMTimeMakeWithSeconds(1.0 / clampedFps, 600);
            cfg.queueDepth = 3;
            cfg.showsCursor = NO;
            if (@available(macOS 13.0, *)) {
                cfg.capturesAudio = NO;
            }

            ChiefScanPaneStreamSession *session = [[ChiefScanPaneStreamSession alloc] init];
            session.callback = callback;
            session.callbackCtx = callback_ctx;
            session.stopped = NO;

            dispatch_queue_attr_t attr = dispatch_queue_attr_make_with_qos_class(
                DISPATCH_QUEUE_SERIAL,
                QOS_CLASS_USER_INITIATED,
                0
            );
            session.sampleQueue = dispatch_queue_create("dev.chief.scan_pane_stream", attr);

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
                    NSString *msg = addErr ? addErr.localizedDescription : @"Failed to add pane SCStream output";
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

            dispatch_time_t startTimeout = dispatch_time(DISPATCH_TIME_NOW, (int64_t)(2.5 * NSEC_PER_SEC));
            if (dispatch_semaphore_wait(startSem, startTimeout) != 0) {
                session.stopped = YES;
                dispatch_sync(session.sampleQueue, ^{ session.callback = NULL; });
                if (out_error) {
                    *out_error = strdup("Timed out starting task-scoped pane SCStream");
                }
                return NULL;
            }
            if (startErr) {
                session.stopped = YES;
                dispatch_sync(session.sampleQueue, ^{ session.callback = NULL; });
                if (out_error) {
                    *out_error = chief_sc_strdup_ns(startErr.localizedDescription);
                }
                return NULL;
            }

            return (void *)CFBridgingRetain(session);
        }
    } else {
        if (out_error) {
            *out_error = strdup("ScreenCaptureKit pane stream requires macOS 12.3+");
        }
        return NULL;
    }
}

void chief_sc_stop_pane_stream(void *handle) {
    if (!handle) {
        return;
    }
    if (@available(macOS 12.3, *)) {
        @autoreleasepool {
            ChiefScanPaneStreamSession *session = (ChiefScanPaneStreamSession *)CFBridgingRelease(handle);
            session.stopped = YES;
            // Drain on the sample queue: a frame handler in flight must finish before the caller
            // frees the callback context.
            dispatch_sync(session.sampleQueue, ^{
                session.callback = NULL;
            });
            if (session.stream) {
                dispatch_semaphore_t sem = dispatch_semaphore_create(0);
                [session.stream stopCaptureWithCompletionHandler:^(NSError *err) {
                    (void)err;
                    dispatch_semaphore_signal(sem);
                }];
                dispatch_time_t timeout = dispatch_time(DISPATCH_TIME_NOW, (int64_t)(1.0 * NSEC_PER_SEC));
                dispatch_semaphore_wait(sem, timeout);
            }
            session.stream = nil;
        }
    }
}
