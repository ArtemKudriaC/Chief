#import <Foundation/Foundation.h>
#import <Vision/Vision.h>
#import <CoreGraphics/CoreGraphics.h>
#import <ImageIO/ImageIO.h>
#import <CoreText/CoreText.h>
#import <stdlib.h>
#import <string.h>

typedef struct {
    char *text;
    double y_top;
    double x_left;
    double width;
    double height;
} ChiefOcrObservation;

typedef struct {
    ChiefOcrObservation *items;
    size_t count;
    char *error;
} ChiefOcrResult;

static char *chief_strdup_ns(NSString *str) {
    if (!str) {
        return NULL;
    }
    const char *utf8 = [str UTF8String];
    if (!utf8) {
        return NULL;
    }
    return strdup(utf8);
}

static ChiefOcrResult chief_run_vision_on_cgimage(
    CGImageRef full_image,
    uint32_t crop_x,
    uint32_t crop_y,
    uint32_t crop_w,
    uint32_t crop_h
) {
    ChiefOcrResult out = { NULL, 0, NULL };
    CGImageRef target_image = full_image;
    CGImageRef cropped_image = NULL;
    if (crop_w > 0 && crop_h > 0) {
        size_t img_w = CGImageGetWidth(full_image);
        size_t img_h = CGImageGetHeight(full_image);
        if (img_w > 0 && img_h > 0) {
            size_t clamped_x = (size_t)crop_x < img_w ? (size_t)crop_x : img_w - 1;
            size_t clamped_y = (size_t)crop_y < img_h ? (size_t)crop_y : img_h - 1;
            size_t max_w = img_w - clamped_x;
            size_t max_h = img_h - clamped_y;
            size_t clamped_w = (size_t)crop_w < max_w ? (size_t)crop_w : max_w;
            size_t clamped_h = (size_t)crop_h < max_h ? (size_t)crop_h : max_h;
            if (clamped_w > 0 && clamped_h > 0) {
                CGRect rect = CGRectMake(
                    (CGFloat)clamped_x,
                    (CGFloat)clamped_y,
                    (CGFloat)clamped_w,
                    (CGFloat)clamped_h
                );
                cropped_image = CGImageCreateWithImageInRect(full_image, rect);
                if (cropped_image) {
                    target_image = cropped_image;
                }
            }
        }
    }

    VNRecognizeTextRequest *request = [[VNRecognizeTextRequest alloc] init];
    request.recognitionLevel = VNRequestTextRecognitionLevelAccurate;
    request.usesLanguageCorrection = YES;
    request.recognitionLanguages = @[ @"ru-RU", @"en-US" ];
    if (@available(macOS 13.0, *)) {
        request.automaticallyDetectsLanguage = YES;
    }

    VNImageRequestHandler *handler =
        [[VNImageRequestHandler alloc] initWithCGImage:target_image options:@{}];
    NSError *err = nil;
    BOOL ok = [handler performRequests:@[ request ] error:&err];

    if (cropped_image) {
        CGImageRelease(cropped_image);
    }

    if (!ok) {
        NSString *msg = err ? err.localizedDescription : @"Vision OCR request failed";
        out.error = chief_strdup_ns(msg);
        return out;
    }

    NSArray<VNRecognizedTextObservation *> *results = request.results;
    if (!results || results.count == 0) {
        return out;
    }

    ChiefOcrObservation *items =
        (ChiefOcrObservation *)calloc(results.count, sizeof(ChiefOcrObservation));
    if (!items) {
        out.error = strdup("Out of memory allocating OCR results");
        return out;
    }

    size_t written = 0;
    for (VNRecognizedTextObservation *obs in results) {
        NSArray<VNRecognizedText *> *candidates = [obs topCandidates:1];
        VNRecognizedText *top = candidates.firstObject;
        if (!top || top.string.length == 0) {
            continue;
        }
        char *copied = chief_strdup_ns(top.string);
        if (!copied) {
            continue;
        }
        CGRect box = obs.boundingBox;
        items[written].text = copied;
        // Convert Vision's normalized bottom-left origin to top-down [0.0..1.0].
        items[written].y_top = 1.0 - (double)(box.origin.y + box.size.height);
        items[written].x_left = (double)box.origin.x;
        items[written].width = (double)box.size.width;
        items[written].height = (double)box.size.height;
        written += 1;
    }

    out.items = items;
    out.count = written;
    return out;
}

ChiefOcrResult chief_vision_ocr_png(
    const uint8_t *png_bytes,
    size_t png_len,
    uint32_t crop_x,
    uint32_t crop_y,
    uint32_t crop_w,
    uint32_t crop_h
) {
    ChiefOcrResult out = { NULL, 0, NULL };
    if (!png_bytes || png_len == 0) {
        out.error = strdup("Empty image buffer passed to Vision OCR");
        return out;
    }

    @autoreleasepool {
        CFDataRef data = CFDataCreate(kCFAllocatorDefault, png_bytes, (CFIndex)png_len);
        if (!data) {
            out.error = strdup("Could not allocate CFData for Vision OCR");
            return out;
        }
        CGImageSourceRef source = CGImageSourceCreateWithData(data, NULL);
        CFRelease(data);
        if (!source) {
            out.error = strdup("Could not create CGImageSource from image buffer");
            return out;
        }
        CGImageRef full_image = CGImageSourceCreateImageAtIndex(source, 0, NULL);
        CFRelease(source);
        if (!full_image) {
            out.error = strdup("Could not decode CGImage from image buffer");
            return out;
        }

        out = chief_run_vision_on_cgimage(full_image, crop_x, crop_y, crop_w, crop_h);
        CGImageRelease(full_image);
        return out;
    }
}

/// Runs in-process Vision OCR directly on a packed 32-bit BGRA frame buffer (zero PNG overhead).
ChiefOcrResult chief_vision_ocr_bgra(
    const uint8_t *bgra_bytes,
    uint32_t width,
    uint32_t height,
    uint32_t bytes_per_row,
    uint32_t crop_x,
    uint32_t crop_y,
    uint32_t crop_w,
    uint32_t crop_h
) {
    ChiefOcrResult out = { NULL, 0, NULL };
    if (!bgra_bytes || width == 0 || height == 0 || bytes_per_row < width * 4) {
        out.error = strdup("Invalid BGRA frame passed to Vision OCR");
        return out;
    }

    @autoreleasepool {
        size_t total_bytes = (size_t)bytes_per_row * (size_t)height;
        CGColorSpaceRef cs = CGColorSpaceCreateDeviceRGB();
        if (!cs) {
            out.error = strdup("Could not allocate RGB colorspace for Vision OCR");
            return out;
        }
        CGDataProviderRef provider =
            CGDataProviderCreateWithData(NULL, bgra_bytes, total_bytes, NULL);
        if (!provider) {
            CGColorSpaceRelease(cs);
            out.error = strdup("Could not create CGDataProvider for BGRA Vision OCR");
            return out;
        }
        CGImageRef full_image = CGImageCreate(
            (size_t)width,
            (size_t)height,
            8,
            32,
            (size_t)bytes_per_row,
            cs,
            kCGBitmapByteOrder32Little | kCGImageAlphaPremultipliedFirst,
            provider,
            NULL,
            false,
            kCGRenderingIntentDefault
        );
        CGDataProviderRelease(provider);
        CGColorSpaceRelease(cs);
        if (!full_image) {
            out.error = strdup("Could not construct CGImage from BGRA buffer");
            return out;
        }

        out = chief_run_vision_on_cgimage(full_image, crop_x, crop_y, crop_w, crop_h);
        CGImageRelease(full_image);
        return out;
    }
}

void chief_vision_ocr_free(ChiefOcrResult result) {
    if (result.items) {
        for (size_t i = 0; i < result.count; i++) {
            free(result.items[i].text);
        }
        free(result.items);
    }
    if (result.error) {
        free(result.error);
    }
}

/// Renders crisp black text lines (supporting Cyrillic & Latin via CoreText) onto a white PNG
/// buffer in memory — used by unit tests to verify native Vision OCR end-to-end.
int chief_render_test_text_png(
    const char *const *lines,
    size_t line_count,
    uint32_t width,
    uint32_t height,
    uint8_t **out_bytes,
    size_t *out_len
) {
    if (!out_bytes || !out_len || width == 0 || height == 0) {
        return -1;
    }
    *out_bytes = NULL;
    *out_len = 0;

    @autoreleasepool {
        CGColorSpaceRef cs = CGColorSpaceCreateDeviceRGB();
        if (!cs) {
            return -1;
        }
        CGContextRef ctx = CGBitmapContextCreate(
            NULL,
            width,
            height,
            8,
            width * 4,
            cs,
            kCGImageAlphaPremultipliedLast | kCGBitmapByteOrder32Big
        );
        CGColorSpaceRelease(cs);
        if (!ctx) {
            return -1;
        }

        // White background.
        CGContextSetRGBFillColor(ctx, 1.0, 1.0, 1.0, 1.0);
        CGContextFillRect(ctx, CGRectMake(0, 0, width, height));

        CTFontRef font = CTFontCreateWithName(CFSTR("Helvetica Neue"), 28.0, NULL);
        if (!font) {
            font = CTFontCreateWithName(CFSTR("Arial"), 28.0, NULL);
        }
        CGColorRef black = CGColorCreateGenericRGB(0.05, 0.05, 0.05, 1.0);

        CGFloat y = (CGFloat)height - 64.0;
        for (size_t i = 0; i < line_count; i++) {
            if (!lines[i]) {
                continue;
            }
            NSString *ns = [NSString stringWithUTF8String:lines[i]];
            if (!ns) {
                continue;
            }
            NSDictionary *attrs = @{
                (__bridge id)kCTFontAttributeName: (__bridge id)font,
                (__bridge id)kCTForegroundColorAttributeName: (__bridge id)black,
            };
            NSAttributedString *attrStr =
                [[NSAttributedString alloc] initWithString:ns attributes:attrs];
            CTLineRef ctLine = CTLineCreateWithAttributedString((__bridge CFAttributedStringRef)attrStr);
            if (ctLine) {
                CGContextSetTextPosition(ctx, 40.0, y);
                CTLineDraw(ctLine, ctx);
                CFRelease(ctLine);
            }
            y -= 52.0;
            if (y < 30.0) {
                break;
            }
        }

        if (black) {
            CGColorRelease(black);
        }
        if (font) {
            CFRelease(font);
        }

        CGImageRef image = CGBitmapContextCreateImage(ctx);
        CGContextRelease(ctx);
        if (!image) {
            return -1;
        }

        CFMutableDataRef png_data = CFDataCreateMutable(kCFAllocatorDefault, 0);
        if (!png_data) {
            CGImageRelease(image);
            return -1;
        }
        CGImageDestinationRef dest =
            CGImageDestinationCreateWithData(png_data, CFSTR("public.png"), 1, NULL);
        if (!dest) {
            CFRelease(png_data);
            CGImageRelease(image);
            return -1;
        }
        CGImageDestinationAddImage(dest, image, NULL);
        BOOL finalized = CGImageDestinationFinalize(dest);
        CFRelease(dest);
        CGImageRelease(image);
        if (!finalized) {
            CFRelease(png_data);
            return -1;
        }

        CFIndex len = CFDataGetLength(png_data);
        if (len <= 0) {
            CFRelease(png_data);
            return -1;
        }
        uint8_t *buf = (uint8_t *)malloc((size_t)len);
        if (!buf) {
            CFRelease(png_data);
            return -1;
        }
        memcpy(buf, CFDataGetBytePtr(png_data), (size_t)len);
        CFRelease(png_data);

        *out_bytes = buf;
        *out_len = (size_t)len;
        return 0;
    }
}

void chief_free_bytes(uint8_t *ptr) {
    free(ptr);
}

/// Computes an Apple Neural Engine `VNFeaturePrintObservation` for a cropped BGRA patch
/// (~3–5 ms on Apple Silicon) and archives it with NSSecureCoding for JSON/disk persistence.
int chief_vision_feature_print_bgra(
    const uint8_t *bgra_bytes,
    uint32_t width,
    uint32_t height,
    uint32_t bytes_per_row,
    uint32_t crop_x,
    uint32_t crop_y,
    uint32_t crop_w,
    uint32_t crop_h,
    uint8_t **out_bytes,
    size_t *out_len
) {
    if (!bgra_bytes || width == 0 || height == 0 || bytes_per_row < width * 4 || !out_bytes || !out_len) {
        return -1;
    }
    *out_bytes = NULL;
    *out_len = 0;

    @autoreleasepool {
        size_t total_bytes = (size_t)bytes_per_row * (size_t)height;
        CGColorSpaceRef cs = CGColorSpaceCreateDeviceRGB();
        if (!cs) {
            return -1;
        }
        CGDataProviderRef provider =
            CGDataProviderCreateWithData(NULL, bgra_bytes, total_bytes, NULL);
        if (!provider) {
            CGColorSpaceRelease(cs);
            return -1;
        }
        CGImageRef full_image = CGImageCreate(
            (size_t)width,
            (size_t)height,
            8,
            32,
            (size_t)bytes_per_row,
            cs,
            kCGBitmapByteOrder32Little | kCGImageAlphaPremultipliedFirst,
            provider,
            NULL,
            false,
            kCGRenderingIntentDefault
        );
        CGDataProviderRelease(provider);
        CGColorSpaceRelease(cs);
        if (!full_image) {
            return -1;
        }

        CGImageRef target = full_image;
        CGImageRef cropped = NULL;
        if (crop_w > 0 && crop_h > 0) {
            size_t cx = (size_t)crop_x < (size_t)width ? (size_t)crop_x : (size_t)width - 1;
            size_t cy = (size_t)crop_y < (size_t)height ? (size_t)crop_y : (size_t)height - 1;
            size_t cw = (size_t)crop_w < ((size_t)width - cx) ? (size_t)crop_w : ((size_t)width - cx);
            size_t ch = (size_t)crop_h < ((size_t)height - cy) ? (size_t)crop_h : ((size_t)height - cy);
            if (cw > 0 && ch > 0) {
                cropped = CGImageCreateWithImageInRect(
                    full_image,
                    CGRectMake((CGFloat)cx, (CGFloat)cy, (CGFloat)cw, (CGFloat)ch)
                );
                if (cropped) {
                    target = cropped;
                }
            }
        }

        VNGenerateImageFeaturePrintRequest *req = [[VNGenerateImageFeaturePrintRequest alloc] init];
        VNImageRequestHandler *handler =
            [[VNImageRequestHandler alloc] initWithCGImage:target options:@{}];
        NSError *err = nil;
        BOOL ok = [handler performRequests:@[ req ] error:&err];
        if (cropped) {
            CGImageRelease(cropped);
        }
        CGImageRelease(full_image);
        if (!ok || req.results.count == 0) {
            return -2;
        }

        VNFeaturePrintObservation *obs = req.results.firstObject;
        NSData *archived = [NSKeyedArchiver archivedDataWithRootObject:obs
                                                 requiringSecureCoding:YES
                                                                 error:&err];
        if (!archived || archived.length == 0) {
            return -3;
        }

        uint8_t *buf = (uint8_t *)malloc(archived.length);
        if (!buf) {
            return -4;
        }
        memcpy(buf, archived.bytes, archived.length);
        *out_bytes = buf;
        *out_len = archived.length;
        return 0;
    }
}

/// Computes Euclidean feature-print distance between two archived `VNFeaturePrintObservation` blobs.
int chief_vision_feature_print_distance(
    const uint8_t *a_bytes,
    size_t a_len,
    const uint8_t *b_bytes,
    size_t b_len,
    float *out_distance
) {
    if (!a_bytes || a_len == 0 || !b_bytes || b_len == 0 || !out_distance) {
        return -1;
    }
    @autoreleasepool {
        NSData *dataA = [NSData dataWithBytesNoCopy:(void *)a_bytes length:a_len freeWhenDone:NO];
        NSData *dataB = [NSData dataWithBytesNoCopy:(void *)b_bytes length:b_len freeWhenDone:NO];
        NSError *err = nil;
        VNFeaturePrintObservation *obsA =
            [NSKeyedUnarchiver unarchivedObjectOfClass:[VNFeaturePrintObservation class]
                                              fromData:dataA
                                                 error:&err];
        if (!obsA) {
            return -2;
        }
        VNFeaturePrintObservation *obsB =
            [NSKeyedUnarchiver unarchivedObjectOfClass:[VNFeaturePrintObservation class]
                                              fromData:dataB
                                                 error:&err];
        if (!obsB) {
            return -3;
        }
        float dist = 0.0f;
        BOOL ok = [obsA computeDistance:&dist toFeaturePrintObservation:obsB error:&err];
        if (!ok) {
            return -4;
        }
        *out_distance = dist;
        return 0;
    }
}
