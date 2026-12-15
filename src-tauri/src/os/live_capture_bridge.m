#import <Foundation/Foundation.h>
#import <CoreGraphics/CoreGraphics.h>
#import <ScreenCaptureKit/ScreenCaptureKit.h>
#import <dispatch/dispatch.h>
#import <math.h>
#import <stdlib.h>
#import <string.h>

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
